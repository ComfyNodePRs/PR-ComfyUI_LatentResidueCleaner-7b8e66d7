import torch
import torch.nn.functional as F
import comfy.utils


# ────────────────────────────────────────────────────────────
# Latent Scrub helpers
# ────────────────────────────────────────────────────────────

def _box_filter(x, r):
    """O(1) box filter via integral images on CUDA in fp32. x: [B,C,H,W]."""
    B, C, H, W = x.shape
    ksize = 2 * r + 1
    # Only cast if not already fp32 — avoids unnecessary copy
    xp = F.pad(x if x.dtype == torch.float32 else x.float(), [r, r, r, r], mode='reflect')
    ii = xp.cumsum(2).cumsum(3)
    ii = F.pad(ii, [1, 0, 1, 0])
    s = ii[:, :, ksize:, ksize:] - ii[:, :, :H, ksize:] - ii[:, :, ksize:, :W] + ii[:, :, :H, :W]
    return (s / (ksize * ksize)).to(x.dtype)


def _guided_filter_cuda(src, radius, eps):
    """Self-guided edge-preserving filter on CUDA. Replaces edgePreservingFilter."""
    mean_I = _box_filter(src, radius)
    var_I = _box_filter(src * src, radius) - mean_I * mean_I
    a = var_I / (var_I + eps)
    del var_I
    b = mean_I * (1.0 - a)
    del mean_I
    result = (_box_filter(a, radius) * src + _box_filter(b, radius)).clamp(0.0, 1.0)
    del a, b
    return result


def _separable_bilateral_cuda(src, d, sigma_color, sigma_space):
    """Separable bilateral filter on CUDA using unfold-based vectorization.
    src: [B,C,H,W] float32 on CUDA, values in [0,1].
    sigma_color: in [0,1] scale (divide OpenCV value by 255).
    Auto-tiles into 2x2 grid when either dimension > 2048.
    """
    r = d // 2
    eff_r = min(r, int(3.0 * sigma_space + 0.5))

    B, C, H, W = src.shape
    if max(H, W) > 2048:
        return _tiled_bilateral(src, d, sigma_color, sigma_space, eff_r)

    return _bilateral_core(src, d, sigma_color, sigma_space, eff_r)


def _tiled_bilateral(src, d, sigma_color, sigma_space, eff_r):
    """Process bilateral in 2x2 tiles with overlap to avoid seam artifacts."""
    B, C, H, W = src.shape
    overlap = eff_r  # overlap must cover the filter radius

    mid_y = H // 2
    mid_x = W // 2

    # Tile boundaries: (y_start, y_end) for the output, (ey_start, ey_end) with overlap for input
    tiles_y = [(0, mid_y), (mid_y, H)]
    tiles_x = [(0, mid_x), (mid_x, W)]

    out = torch.empty_like(src)

    for (y0, y1), (x0, x1) in [(ty, tx) for ty in tiles_y for tx in tiles_x]:
        # Expand tile with overlap (clamped to image bounds)
        ey0 = max(0, y0 - overlap)
        ey1 = min(H, y1 + overlap)
        ex0 = max(0, x0 - overlap)
        ex1 = min(W, x1 + overlap)

        tile = src[:, :, ey0:ey1, ex0:ex1]
        filtered = _bilateral_core(tile, d, sigma_color, sigma_space, eff_r)

        # Crop back to the non-overlapped region
        crop_y0 = y0 - ey0
        crop_y1 = crop_y0 + (y1 - y0)
        crop_x0 = x0 - ex0
        crop_x1 = crop_x0 + (x1 - x0)

        out[:, :, y0:y1, x0:x1] = filtered[:, :, crop_y0:crop_y1, crop_x0:crop_x1]
        del tile, filtered

    return out


def _bilateral_core(src, d, sigma_color, sigma_space, eff_r):
    """Core bilateral filter on a single tile/image."""
    sc2 = 2.0 * (sigma_color ** 2)
    ss2 = 2.0 * (sigma_space ** 2)
    eff_d = 2 * eff_r + 1

    offsets = torch.arange(-eff_r, eff_r + 1, device=src.device, dtype=torch.float32)
    spatial_w = torch.exp(-offsets ** 2 / ss2)

    use_half = src.device.type == 'cuda' and torch.cuda.get_device_capability(src.device)[0] >= 7
    dtype = torch.float16 if use_half else torch.float32
    sc2_val = torch.tensor(sc2, device=src.device, dtype=dtype)  # Pre-compute once
    spatial_w_h = spatial_w.to(dtype)  # Pre-cast once

    def pass_1d(x, axis):
        B, C, H, W = x.shape
        if axis == 3:
            xp = F.pad(x, [eff_r, eff_r, 0, 0], mode='reflect')
        else:
            xp = F.pad(x, [0, 0, eff_r, eff_r], mode='reflect')

        x_h = x.to(dtype)
        xp_h = xp.to(dtype)

        # Use unfold to get all shifted windows
        if axis == 3:
            windows = xp_h.unfold(3, eff_d, 1)
        else:
            windows = xp_h.unfold(2, eff_d, 1)
        del xp, xp_h

        wsum = torch.zeros(B, C, H, W, device=x.device, dtype=dtype)
        wnorm = torch.zeros(B, 1, H, W, device=x.device, dtype=dtype)

        # Process in chunks of 64 — safe for any image size, negligible overhead
        chunk = 64
        for start in range(0, eff_d, chunk):
            end = min(start + chunk, eff_d)
            w_chunk = windows[..., start:end]

            diff = x_h.unsqueeze(-1) - w_chunk
            color_dist_sq = (diff * diff).sum(dim=1, keepdim=True)
            del diff

            sw = spatial_w_h[start:end]
            w = torch.exp(-color_dist_sq / sc2_val) * sw
            del color_dist_sq

            wsum += (w_chunk * w).sum(dim=-1)
            wnorm += w.sum(dim=-1)
            del w_chunk, w

        del windows
        result = wsum / (wnorm + 1e-10)
        del wsum, wnorm
        return result

    out = pass_1d(src, axis=3)  # horizontal
    out = pass_1d(out, axis=2)  # vertical
    return out.float().clamp(0.0, 1.0)


# ────────────────────────────────────────────────────────────
# Flat Snap helpers — GPU connected component labeling
# ────────────────────────────────────────────────────────────

def _connected_components_gpu(img, threshold):
    """Find connected components where adjacent pixels differ by <= threshold.

    img: [H, W, C] float32 tensor.
    threshold: max per-channel distance to be connected.

    Returns: labels [H, W] int64 tensor where each connected region has a unique ID.
    """
    H, W, C = img.shape
    device = img.device
    N = H * W

    h_conn = (img[:, :-1, :] - img[:, 1:, :]).abs().max(dim=2).values <= threshold
    v_conn = (img[:-1, :, :] - img[1:, :, :]).abs().max(dim=2).values <= threshold

    labels = torch.arange(N, device=device, dtype=torch.int64).reshape(H, W)

    max_iters = int(torch.tensor(max(H, W)).float().log2().item()) * 2 + 20

    for _ in range(max_iters):
        old_labels = labels.clone()

        update = h_conn & (labels[:, 1:] < labels[:, :-1])
        labels[:, :-1] = torch.where(update, labels[:, 1:], labels[:, :-1])

        update = h_conn & (labels[:, :-1] < labels[:, 1:])
        labels[:, 1:] = torch.where(update, labels[:, :-1], labels[:, 1:])

        update = v_conn & (labels[1:, :] < labels[:-1, :])
        labels[:-1, :] = torch.where(update, labels[1:, :], labels[:-1, :])

        update = v_conn & (labels[:-1, :] < labels[1:, :])
        labels[1:, :] = torch.where(update, labels[:-1, :], labels[1:, :])

        flat = labels.reshape(-1)
        flat = flat[flat]
        flat = flat[flat]
        labels = flat.reshape(H, W)

        if (labels == old_labels).all():
            break

    return labels


def _snap_components(img, labels, min_area, max_spread):
    """Snap each connected component to its mean color.

    img: [H, W, C] float32.
    labels: [H, W] int64 component IDs.
    min_area: only snap components with >= this many pixels.
    max_spread: max color range (max-min) within a region to be snapped.

    Returns: [H, W, C] float32.
    """
    H, W, C = img.shape
    device = img.device

    flat_labels = labels.reshape(-1)
    flat_img = img.reshape(-1, C)

    unique_labels, inverse = torch.unique(flat_labels, return_inverse=True)
    K = unique_labels.shape[0]

    counts = torch.zeros(K, device=device, dtype=torch.int64)
    counts.scatter_add_(0, inverse, torch.ones_like(inverse))

    color_sums = torch.zeros(K, C, device=device, dtype=torch.float64)
    for c in range(C):
        color_sums[:, c].scatter_add_(0, inverse, flat_img[:, c].double())

    means = (color_sums / counts.unsqueeze(1).double()).float()

    comp_min = torch.full((K, C), float('inf'), device=device, dtype=torch.float32)
    comp_max = torch.full((K, C), float('-inf'), device=device, dtype=torch.float32)
    for c in range(C):
        comp_min[:, c].scatter_reduce_(0, inverse, flat_img[:, c], reduce='amin')
        comp_max[:, c].scatter_reduce_(0, inverse, flat_img[:, c], reduce='amax')

    spread = (comp_max - comp_min).max(dim=1).values
    del comp_min, comp_max

    result = flat_img.clone()
    pixel_counts = counts[inverse]
    pixel_spread = spread[inverse]
    snap_mask = (pixel_counts >= min_area) & (pixel_spread <= max_spread)

    result[snap_mask] = means[inverse[snap_mask]]

    return result.reshape(H, W, C)


# ────────────────────────────────────────────────────────────
# Hue Snap helpers — HSV conversion and hue consensus
# ────────────────────────────────────────────────────────────

def _rgb_to_hsv(rgb):
    """RGB [0,1] → HSV. rgb: [B,3,H,W]. Returns [B,3,H,W] with H in [0,1]."""
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    cmax = torch.max(rgb, dim=1, keepdim=True).values
    cmin = torch.min(rgb, dim=1, keepdim=True).values
    delta = cmax - cmin

    h = torch.zeros_like(r)
    mask_r = (cmax == r) & (delta > 0)
    mask_g = (cmax == g) & (delta > 0) & ~mask_r
    mask_b = (cmax == b) & (delta > 0) & ~mask_r & ~mask_g

    h[mask_r] = (((g - b) / delta) % 6.0)[mask_r] / 6.0
    h[mask_g] = (((b - r) / delta) + 2.0)[mask_g] / 6.0
    h[mask_b] = (((r - g) / delta) + 4.0)[mask_b] / 6.0

    s = torch.where(cmax > 0, delta / cmax, torch.zeros_like(cmax))

    return torch.cat([h, s, cmax], dim=1)


def _hsv_to_rgb(hsv):
    """HSV → RGB [0,1]. hsv: [B,3,H,W] with H in [0,1]."""
    h, s, v = hsv[:, 0:1] * 6.0, hsv[:, 1:2], hsv[:, 2:3]
    c = v * s
    x = c * (1.0 - (h % 2.0 - 1.0).abs())
    m = v - c

    hi = h.long() % 6
    r = torch.zeros_like(h)
    g = torch.zeros_like(h)
    b = torch.zeros_like(h)

    mask0 = hi == 0
    mask1 = hi == 1
    mask2 = hi == 2
    mask3 = hi == 3
    mask4 = hi == 4
    mask5 = hi == 5

    r[mask0] = c[mask0]; g[mask0] = x[mask0]
    r[mask1] = x[mask1]; g[mask1] = c[mask1]
    g[mask2] = c[mask2]; b[mask2] = x[mask2]
    g[mask3] = x[mask3]; b[mask3] = c[mask3]
    r[mask4] = x[mask4]; b[mask4] = c[mask4]
    r[mask5] = c[mask5]; b[mask5] = x[mask5]

    return torch.cat([r + m, g + m, b + m], dim=1).clamp(0.0, 1.0)


def _hue_snap_extremes(rgb, near_white, near_black):
    """Snap hue of near-white and near-black pixels to their group's consensus hue.

    rgb: [B, 3, H, W] float32 [0,1].
    near_white: threshold (0-1) — pixels where ALL RGB channels > (1 - near_white).
    near_black: threshold (0-1) — pixels where ALL RGB channels < near_black.
    """
    B, C, H, W = rgb.shape
    hsv = _rgb_to_hsv(rgb)
    h = hsv[:, 0:1]
    s = hsv[:, 1:2]
    v = hsv[:, 2:3]

    result_h = h.clone()

    for bi in range(B):
        hi = h[bi, 0]
        ri = rgb[bi, 0]
        gi = rgb[bi, 1]
        bi_ch = rgb[bi, 2]

        white_mask = (ri > (1.0 - near_white)) & (gi > (1.0 - near_white)) & (bi_ch > (1.0 - near_white))
        black_mask = (ri < near_black) & (gi < near_black) & (bi_ch < near_black)
        extreme_mask = white_mask | black_mask

        if extreme_mask.any():
            extreme_hues = hi[extreme_mask]
            angles = extreme_hues * 2.0 * 3.14159265
            mean_sin = angles.sin().mean()
            mean_cos = angles.cos().mean()
            consensus_hue = (torch.atan2(mean_sin, mean_cos) / (2.0 * 3.14159265)) % 1.0

            result_h[bi, 0, extreme_mask] = consensus_hue

    hsv_out = torch.cat([result_h, s, v], dim=1)
    return _hsv_to_rgb(hsv_out)


# ────────────────────────────────────────────────────────────
# ComfyUI Node
# ────────────────────────────────────────────────────────────

class LatentScrubNode:
    """Latent Residue Cleaner — removes diffusion noise residue from AI-generated images.
    Pipeline: Guided Filter → Separable Bilateral → Flat Snap → Hue Snap."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "scrub_edge_sigma_s": ("FLOAT", {
                    "default": 128.0,
                    "min": 0.0,
                    "max": 200.0,
                    "step": 1.0,
                    "display_name": "Latent Scrub: Edge Sigma S",
                    "tooltip": "Edge Preserving: spatial sigma (0-200)",
                }),
                "scrub_edge_sigma_r": ("FLOAT", {
                    "default": 0.01,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "display_name": "Latent Scrub: Edge Sigma R",
                    "tooltip": "Edge Preserving: color sigma (0-1)",
                }),
                "scrub_bilateral_d": ("INT", {
                    "default": 256,
                    "min": 1,
                    "max": 512,
                    "step": 1,
                    "display_name": "Latent Scrub: Bilateral D",
                    "tooltip": "Bilateral: pixel neighborhood diameter (256 recommended)",
                }),
                "scrub_bilateral_sigma_color": ("FLOAT", {
                    "default": 4.0,
                    "min": 0.0,
                    "max": 300.0,
                    "step": 1.0,
                    "display_name": "Latent Scrub: Bilateral Sigma Color",
                    "tooltip": "Bilateral: sigma in color space",
                }),
                "scrub_bilateral_sigma_space": ("FLOAT", {
                    "default": 80.0,
                    "min": 0.0,
                    "max": 300.0,
                    "step": 1.0,
                    "display_name": "Latent Scrub: Bilateral Sigma Space",
                    "tooltip": "Bilateral: sigma in coordinate space",
                }),
                "flat_snap_threshold": ("INT", {
                    "default": 4,
                    "min": 1,
                    "max": 25,
                    "step": 1,
                    "display_name": "Flat Snap: Threshold",
                    "tooltip": "Max color difference (0-255) between adjacent pixels to be connected. 4 = very tight.",
                }),
                "flat_snap_min_area": ("INT", {
                    "default": 8,
                    "min": 1,
                    "max": 1000,
                    "step": 1,
                    "display_name": "Flat Snap: Min Area",
                    "tooltip": "Minimum region size (pixels) to snap.",
                }),
                "flat_snap_max_spread": ("INT", {
                    "default": 8,
                    "min": 1,
                    "max": 128,
                    "step": 1,
                    "display_name": "Flat Snap: Max Spread",
                    "tooltip": "Max total color range (0-255) within a region. Protects gradients.",
                }),
                "hue_snap_near_extreme": ("INT", {
                    "default": 2,
                    "min": 1,
                    "max": 128,
                    "step": 1,
                    "display_name": "Hue Snap: Near Extreme",
                    "tooltip": "How close to pure white/black (0-255) to snap hue. 2 = only nearly pure white/black.",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "apply_filters"
    CATEGORY = "image/filters"

    def apply_filters(
        self,
        image: torch.Tensor,
        scrub_edge_sigma_s: float,
        scrub_edge_sigma_r: float,
        scrub_bilateral_d: int,
        scrub_bilateral_sigma_color: float,
        scrub_bilateral_sigma_space: float,
        flat_snap_threshold: int,
        flat_snap_min_area: int,
        flat_snap_max_spread: int,
        hue_snap_near_extreme: int,
    ) -> tuple:
        batch_size = image.shape[0]
        pbar = comfy.utils.ProgressBar(batch_size * 3)

        with torch.no_grad():
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            image = image.to(device)

            # ── Stage 1: Latent Scrub (guided + bilateral) ──
            t = image.permute(0, 3, 1, 2).contiguous()

            guided_r = max(1, int(scrub_edge_sigma_s) // 2)
            guided_eps = scrub_edge_sigma_r ** 2
            t = _guided_filter_cuda(t, radius=guided_r, eps=guided_eps)

            sigma_c_normalized = scrub_bilateral_sigma_color / 255.0
            t = _separable_bilateral_cuda(t, d=scrub_bilateral_d,
                                          sigma_color=sigma_c_normalized,
                                          sigma_space=scrub_bilateral_sigma_space)

            output = t.permute(0, 2, 3, 1)
            del t
            pbar.update(batch_size)

            # ── Stage 2: Flat Snap ──
            threshold_f = flat_snap_threshold / 255.0
            max_spread_f = flat_snap_max_spread / 255.0

            snapped = []
            for i in range(batch_size):
                img = output[i]
                labels = _connected_components_gpu(img, threshold_f)
                snapped.append(_snap_components(img, labels, flat_snap_min_area, max_spread_f))
            output = torch.stack(snapped, dim=0)
            del snapped
            pbar.update(batch_size)

            # ── Stage 3: Hue Snap ──
            t = output.permute(0, 3, 1, 2).contiguous()
            near_f = hue_snap_near_extreme / 255.0
            t = _hue_snap_extremes(t, near_f, near_f)
            output = t.permute(0, 2, 3, 1)
            del t
            pbar.update(batch_size)

        return (output,)
