"""Reference topology tokens for a single in-memory grayscale image.

This CPU adaptation of the original offline builder keeps the skeleton graph,
Laplacian features and node-first sampling. The caller supplies the sampling
seed directly. No file operations or per-image metadata are involved.
"""

import networkx as nx
import numpy as np
import torch
from scipy.ndimage import convolve
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize

K_TOKENS = 256
LAPPE_DIM = 8
EDGE_SAMPLES_PER_EDGE = 6
MIN_FG_PIXELS = 8
TOKEN_DIM = 9 + LAPPE_DIM

N8 = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)


def neighbours8(r, c, shape):
    """Yield valid adjacent pixels in fixed row-major order."""
    H, W = shape
    for dr, dc in N8:
        nr, nc = r + dr, c + dc
        if 0 <= nr < H and 0 <= nc < W:
            yield nr, nc


def degree_map(skel_bool: np.ndarray) -> np.ndarray:
    """Count foreground pixels in each eight-neighborhood with zero padding."""
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.int32)
    return convolve(skel_bool.astype(np.int32), kernel, mode="constant", cval=0)


def extract_rtt_graph(skel_bool: np.ndarray) -> nx.Graph:
    """Trace degree-two chains between nodes in a one-pixel-wide skeleton.

    Nodes receive consecutive IDs in row-major order. As in the archived
    implementation, parallel paths collapse to a single undirected edge.
    A pure cycle with no nodes produces an empty graph.
    """
    deg = degree_map(skel_bool)

    node_pixels = list(zip(*np.where((skel_bool) & (deg != 2))))
    node_pixels = sorted(node_pixels, key=lambda p: (p[0], p[1]))
    pixel2nid = {p: i for i, p in enumerate(node_pixels)}

    G = nx.Graph()
    for i, p in enumerate(node_pixels):
        ntype = "endpoint" if deg[p] == 1 else "junction"
        G.add_node(i, pos=p, degree=int(deg[p]), type=ntype)

    if len(node_pixels) == 0:
        return G

    visited_pix = set()
    stack = []
    for nid, p in enumerate(node_pixels):
        for q in neighbours8(p[0], p[1], skel_bool.shape):
            if skel_bool[q] and (q not in visited_pix):
                stack.append((nid, p, q))

    while stack:
        nid_start, prev, curr = stack.pop()
        path = [prev]

        while True:
            path.append(curr)
            visited_pix.add(curr)

            if curr in pixel2nid and curr != prev:
                nid_end = pixel2nid[curr]
                if nid_start != nid_end:
                    if not G.has_edge(nid_start, nid_end):
                        G.add_edge(nid_start, nid_end, pixels=path.copy())
                break

            nxt_candidates = [
                n for n in neighbours8(curr[0], curr[1], skel_bool.shape)
                if skel_bool[n] and n != prev
            ]
            if not nxt_candidates:
                break

            nxt_candidates = sorted(nxt_candidates, key=lambda p: (p[0], p[1]))
            nxt = nxt_candidates[0]
            prev, curr = curr, nxt

        if curr in pixel2nid:
            nid_curr = pixel2nid[curr]
            for q in neighbours8(curr[0], curr[1], skel_bool.shape):
                if skel_bool[q] and (q not in visited_pix):
                    stack.append((nid_curr, curr, q))

    return G


def laplacian_pe(G: nx.Graph, dim: int) -> np.ndarray:
    """Skip the first graph Laplacian eigenvector and retain up to dim more.

    Each column's largest absolute entry is made nonnegative. For repeated
    eigenvalues the basis can still vary across numerical libraries.
    """
    N = G.number_of_nodes()
    if N <= 1 or dim <= 0:
        return np.zeros((N, dim), dtype=np.float32)

    A = np.zeros((N, N), dtype=np.float32)
    for u, v in G.edges():
        A[u, v] = 1.0
        A[v, u] = 1.0
    D = np.diag(A.sum(axis=1))
    L = D - A

    _, evecs = np.linalg.eigh(L)
    evecs = evecs[:, 1 : 1 + dim]
    if evecs.shape[1] < dim:
        pad = np.zeros((N, dim - evecs.shape[1]), dtype=np.float32)
        evecs = np.concatenate([evecs, pad], axis=1)

    for j in range(dim):
        col = evecs[:, j]
        idx = int(np.argmax(np.abs(col)))
        if col[idx] < 0:
            evecs[:, j] = -col

    return evecs.astype(np.float32)


def binarize_for_skeleton(gray: np.ndarray) -> np.ndarray:
    """Use Otsu thresholding with the original low-foreground polarity fallback."""
    try:
        thr = threshold_otsu(gray)
    except (ValueError, IndexError, FloatingPointError):
        thr = 0.5

    b1 = gray < thr
    if b1.sum() < MIN_FG_PIXELS:
        b2 = gray > thr
        if b2.sum() > b1.sum():
            return b2
    return b1


def bbox_from_rtt_mask(rtt_mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return the inclusive (top, bottom, left, right) limits of the skeleton."""
    ys, xs = np.where(rtt_mask)
    if len(ys) == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    return (y0, y1, x0, x1)


def norm_xy_in_bbox(
    y: int, x: int, bbox: tuple[int, int, int, int]
) -> tuple[float, float]:
    """Express a pixel's position relative to the skeleton's bounding box."""
    y0, y1, x0, x1 = bbox
    w = max(1.0, float(x1 - x0))
    h = max(1.0, float(y1 - y0))
    x_rel = (float(x) - float(x0)) / (w + 1e-6)
    y_rel = (float(y) - float(y0)) / (h + 1e-6)
    x_rel = float(np.clip(x_rel, 0.0, 1.0))
    y_rel = float(np.clip(y_rel, 0.0, 1.0))
    return x_rel, y_rel


def build_rtt(
    gray: np.ndarray, *, seed: int = 0, k: int = K_TOKENS
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build padded reference topology tokens and their validity mask on CPU.

    Args:
        gray: A two-dimensional array of finite intensities in [0, 1].
            The expected input has dark strokes on a white background.
        seed: Nonnegative integer used for subsampling without replacement.
            Both sampling stages start from this seed, as in the original
            builder, which derived the seed from the source image path.
        k: Positive token budget. Nodes have priority over edge samples.

    Returns:
        A float32 tensor of shape (k, 17) and a boolean mask of shape (k,).
        The first nine entries encode the node/edge flags, endpoint/junction
        flags, normalized degree, relative x and y, relative edge length and
        position along the edge. The last eight entries encode graph position.
        Padding is zero with a False mask. Empty or constant images and
        skeletons with fewer than eight pixels produce only padding.
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError("k must be a positive integer")
    seed, k = int(seed), int(k)
    gray = np.asarray(gray)
    if gray.ndim != 2 or gray.dtype.kind not in "buif":
        raise ValueError("gray must be a two-dimensional real array")
    if not np.isfinite(gray).all() or np.any(gray < 0) or np.any(gray > 1):
        raise ValueError("gray must contain finite values in [0, 1]")

    device = torch.device("cpu")
    out_rtt_tokens = torch.zeros((k, TOKEN_DIM), dtype=torch.float32, device=device)
    out_rtt_mask = torch.zeros(k, dtype=torch.bool, device=device)
    gray = np.ascontiguousarray(gray, dtype=np.float32)
    if gray.size == 0 or gray.min() == gray.max():
        return out_rtt_tokens, out_rtt_mask

    bin_rtt_mask = binarize_for_skeleton(gray)
    skel = skeletonize(bin_rtt_mask).astype(bool)
    if skel.sum() < MIN_FG_PIXELS:
        return out_rtt_tokens, out_rtt_mask

    bbox = bbox_from_rtt_mask(skel)
    if bbox is None:
        return out_rtt_tokens, out_rtt_mask

    G = extract_rtt_graph(skel)
    node_pe = torch.from_numpy(laplacian_pe(G, LAPPE_DIM))
    num_nodes = G.number_of_nodes()

    max_edge_len = 1
    for _, _, data in G.edges(data=True):
        px = data.get("pixels", [])
        if len(px) > max_edge_len:
            max_edge_len = len(px)

    rtt_list: list[torch.Tensor] = []
    t_node = torch.tensor([1.0, 0.0], dtype=torch.float32, device=device)
    t_edge = torch.tensor([0.0, 1.0], dtype=torch.float32, device=device)
    no_role = torch.zeros(2, dtype=torch.float32, device=device)

    for nid, data in G.nodes(data=True):
        y, x = data["pos"]
        deg = int(data.get("degree", 0))
        ntype = data.get("type", "junction")
        role = [1.0, 0.0] if ntype == "endpoint" else [0.0, 1.0]
        nk = torch.tensor(role, dtype=torch.float32, device=device)

        degree_norm = float(np.clip(deg / 8.0, 0.0, 1.0))
        x_rel, y_rel = norm_xy_in_bbox(y, x, bbox)

        scalars = torch.tensor(
            [degree_norm, x_rel, y_rel, 0.0, 0.0],
            dtype=torch.float32,
            device=device,
        )
        feat = torch.cat([t_node, nk, scalars, node_pe[nid]], dim=0)
        rtt_list.append(feat)

    # With no graph edges, use skeleton pixels and zero positional features.
    if G.number_of_edges() == 0 or num_nodes == 0:
        ys, xs = np.where(skel)
        pts = list(zip(ys.tolist(), xs.tolist()))
        rng = np.random.default_rng(seed)
        if len(pts) > k:
            idx = rng.choice(len(pts), size=k, replace=False)
            pts = [pts[i] for i in idx]

        pe0 = torch.zeros((LAPPE_DIM,), dtype=torch.float32, device=device)

        for j, (y, x) in enumerate(pts):
            degree_norm = 0.0
            x_rel, y_rel = norm_xy_in_bbox(y, x, bbox)
            edge_len_norm = 1.0
            dist_norm = float(j / max(1, len(pts) - 1))

            scalars = torch.tensor(
                [degree_norm, x_rel, y_rel, edge_len_norm, dist_norm],
                dtype=torch.float32,
                device=device,
            )
            feat = torch.cat([t_edge, no_role, scalars, pe0], dim=0)
            rtt_list.append(feat)
    else:
        for u, v, data in G.edges(data=True):
            pixels = data.get("pixels", [])
            if len(pixels) < 2:
                continue

            L = len(pixels)
            edge_len_norm = float(np.clip(L / float(max_edge_len), 0.0, 1.0))

            pe_u = node_pe[u]
            pe_v = node_pe[v]

            sample_ids = np.linspace(0, L - 1, EDGE_SAMPLES_PER_EDGE).round().astype(int)
            for sid in np.unique(sample_ids):
                y, x = pixels[sid]
                x_rel, y_rel = norm_xy_in_bbox(y, x, bbox)

                dist_norm = float(sid / max(1, L - 1))
                pe = (1.0 - dist_norm) * pe_u + dist_norm * pe_v

                degree_norm = 0.0

                scalars = torch.tensor(
                    [degree_norm, x_rel, y_rel, edge_len_norm, dist_norm],
                    dtype=torch.float32,
                    device=device,
                )
                feat = torch.cat([t_edge, no_role, scalars, pe], dim=0)
                rtt_list.append(feat)

    # Retain the node prefix and use the remaining slots for edge samples.
    rtt_tensor = torch.stack(rtt_list, dim=0)
    rng = np.random.default_rng(seed)
    if rtt_tensor.shape[0] > k:
        n_keep = min(num_nodes, k)
        remaining = k - n_keep
        idx_nodes = np.arange(n_keep)

        if remaining > 0:
            idx_edges_all = np.arange(num_nodes, rtt_tensor.shape[0])
            if len(idx_edges_all) > remaining:
                idx_edges = rng.choice(idx_edges_all, size=remaining, replace=False)
            else:
                idx_edges = idx_edges_all
            idx = np.concatenate([idx_nodes, np.array(idx_edges, dtype=np.int64)], axis=0)
        else:
            idx = idx_nodes

        idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)
        rtt_tensor = rtt_tensor.index_select(0, idx_t)

    n_valid = min(k, rtt_tensor.shape[0])
    if n_valid > 0:
        out_rtt_tokens[:n_valid] = rtt_tensor[:n_valid]
        out_rtt_mask[:n_valid] = True
    return out_rtt_tokens, out_rtt_mask
