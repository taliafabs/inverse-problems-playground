import numpy as np
from scipy.ndimage import gaussian_filter

rng = np.random.default_rng(123)

# synthetic data,
n_examples = 200
s = 0.05                      # noise sd

# latent state setup 
grid_size = 16
d = grid_size**2 # latent dimension
rows, cols = np.mgrid[0:grid_size, 0:grid_size]

# observed data setup (obs_size x obs_size grid, flattened to k, lower-dimensional than latent: k < d)
obs_size = 8                  # try 4, 8, 16 (divisors of grid_size)
k = obs_size**2 # observed data dimension
block = grid_size // obs_size # latent pixels per scan pixel, per side

# encode a low-sensitivity region on the latent grid
low_sensitivity_region = ((rows - 11.5)/2.5)**2 + ((cols - 7.5)/5.0)**2 <= 1

# ---------- helpers for the latent state ----------
def blob(r0, c0, sd, amp):
    """soft-edged lesion centred at (r0, c0)"""
    return amp * np.exp(-((rows - r0)**2 + (cols - c0)**2) / (2 * sd**2))

def random_location(rng, in_region):
    """random (row, col) inside or outside the low-sensitivity region"""
    r_idx, c_idx = np.where(low_sensitivity_region == in_region)
    i = rng.integers(len(r_idx))
    return r_idx[i] + rng.uniform(-0.4, 0.4), c_idx[i] + rng.uniform(-0.4, 0.4)

# ---------- generate the true latent state u ----------
def make_latent_state(rng, p_none=0.15, p_extensive=0.15):
    """
    generate true latent state u (the pattern we never actually observe).
    each patient draws their own tendencies, then their lesions,
    so number, type and placement are all random.
    about 15% of diseased patients have extensive disease (many lesions).
    """
    u = np.zeros((grid_size, grid_size))
    if rng.random() < p_none:                    # truly no disease
        return u, [], {"none": True, "extensive": False}

    extensive = rng.random() < p_extensive
    lam = rng.uniform(15, 25) if extensive else rng.uniform(1, 7)   # expected number of lesions
    n_lesions = max(1, rng.poisson(lam))

    p_faint  = rng.uniform(0, 1)                 # how superficial-like this patient's disease is
    p_inside = rng.uniform(0, 1)                 # how concentrated in the low-sensitivity region

    lesions = []
    for _ in range(n_lesions):
        faint = rng.random() < p_faint
        if faint:
            sd, amp = rng.uniform(0.6, 1.0), rng.uniform(0.12, 0.30)
        else:
            sd, amp = rng.uniform(0.9, 1.6), rng.uniform(0.25, 0.50)
        inside = bool(rng.random() < p_inside)
        r0, c0 = random_location(rng, in_region=inside)
        u += blob(r0, c0, sd, amp)
        lesions.append({"faint": faint, "inside": inside, "r0": r0, "c0": c0, "sd": sd, "amp": amp})

    info = {"none": False, "extensive": extensive, "lam": lam,
            "p_faint": p_faint, "p_inside": p_inside}
    return np.clip(u, 0, 0.5), lesions, info

# ---------- forward model G(u) = A u = V B u ----------
# A = VB (k x d): matrix from the forward model.
  # V (k x d): "visibility" matrix. Each latent pixel i gets a visibility v_i in (0, 1),
  #            and each scan pixel averages a block x block patch of visible latent pixels.
  #            So V = D diag(v), with D the block-averaging (downsampling) matrix.
  # B (d x d): blurs the entire latent grid (same blur everywhere).
# E[v_i] is lower in the low-sensitivity region, and v_i is drawn from a wider/lower range there.

blur_sd = 1.0
v_range_outside = (0.85, 0.99)   # visibility range outside the region
v_range_inside  = (0.20, 0.80)   # lower, wider range inside the region

B = np.zeros((d, d))                              # blur matrix
for j in range(d):
    e = np.zeros(d); e[j] = 1.0
    B[:, j] = gaussian_filter(e.reshape(grid_size, grid_size), blur_sd, mode="constant").ravel()

D = np.zeros((k, d))                              # block-average downsampling
for i in range(obs_size):
    for j in range(obs_size):
        patch = np.zeros((grid_size, grid_size))
        patch[i*block:(i+1)*block, j*block:(j+1)*block] = 1.0 / block**2
        D[i*obs_size + j] = patch.ravel()

inside = low_sensitivity_region.ravel()

def make_V(rng):
    """k x d visibility matrix: draw v_i per latent pixel, then downsample"""
    v = rng.uniform(*v_range_outside, d)
    v[inside] = rng.uniform(*v_range_inside, inside.sum())
    return D @ np.diag(v), v

def make_A(rng):
    """A = V B  (k x d)"""
    V, v = make_V(rng)
    return V @ B, v

# ---------- case makers (each returns one example) ----------
def make_sparse_scatter_example(rng, n_spots_range=(3, 10), frac_inside=0.8):
    """
    a few small, faint spots scattered mostly inside the low-sensitivity region:
    the 'subtle scatter' case, as opposed to large, easily detectable clusters.
    number of spots is random, uniform on n_spots_range (inclusive).
    """
    n_spots = int(rng.integers(n_spots_range[0], n_spots_range[1] + 1))
    u = np.zeros((grid_size, grid_size))
    lesions = []
    for _ in range(n_spots):
        inside_spot = bool(rng.random() < frac_inside)
        r0, c0 = random_location(rng, in_region=inside_spot)
        sd, amp = rng.uniform(0.5, 0.8), rng.uniform(0.10, 0.20)   # small and faint
        u += blob(r0, c0, sd, amp)
        lesions.append({"faint": True, "inside": inside_spot, "r0": r0, "c0": c0, "sd": sd, "amp": amp})
    u = np.clip(u, 0, 0.5).flatten()
    A, v = make_A(rng)
    y = A @ u + rng.normal(0, s, k)
    info = {"none": False, "extensive": False, "sparse_scatter": True}
    return {"u": u, "y": y, "v": v, "sens": v[inside].mean(),
            "lesions": lesions, "info": info}

def make_sparse_all_around(rng, n_spots_range=(3, 10)):
    """
    a few small, faint spots scattered anywhere on the grid, inside or outside
    the low-sensitivity region: comparison for make_sparse_scatter_example.
    number of spots is random, uniform on n_spots_range (inclusive).
    """
    n_spots = int(rng.integers(n_spots_range[0], n_spots_range[1] + 1))
    u = np.zeros((grid_size, grid_size))
    lesions = []
    for _ in range(n_spots):
        r0, c0 = rng.uniform(0, grid_size - 1, size=2)              # anywhere on the grid
        inside_spot = bool(low_sensitivity_region[int(round(r0)), int(round(c0))])
        sd, amp = rng.uniform(0.5, 0.8), rng.uniform(0.10, 0.20)   # small and faint
        u += blob(r0, c0, sd, amp)
        lesions.append({"faint": True, "inside": inside_spot, "r0": r0, "c0": c0, "sd": sd, "amp": amp})
    u = np.clip(u, 0, 0.5).flatten()
    A, v = make_A(rng)
    y = A @ u + rng.normal(0, s, k)
    info = {"none": False, "extensive": False, "sparse_scatter": True}
    return {"u": u, "y": y, "v": v, "sens": v[inside].mean(),
            "lesions": lesions, "info": info}

def make_dense_example(rng, in_region, n_blobs_range=(1, 3)):
    """a few large, bright blobs: the easy-to-see 'smoking gun' case"""
    n = int(rng.integers(n_blobs_range[0], n_blobs_range[1] + 1))
    u = np.zeros((grid_size, grid_size))
    lesions = []
    for _ in range(n):
        r0, c0 = random_location(rng, in_region=in_region)
        sd, amp = rng.uniform(1.2, 1.8), rng.uniform(0.35, 0.50)  # large and bright
        u += blob(r0, c0, sd, amp)
        lesions.append({"faint": False, "inside": in_region, "r0": r0, "c0": c0, "sd": sd, "amp": amp})
    u = np.clip(u, 0, 0.5).flatten()
    A, v = make_A(rng)
    y = A @ u + rng.normal(0, s, k)
    return {"u": u, "y": y, "v": v, "sens": v[inside].mean(), "lesions": lesions,
            "info": {"none": False, "extensive": False}}

def make_clear(rng):
    """no disease at all (baseline)"""
    u = np.zeros(d)
    A, v = make_A(rng)
    y = A @ u + rng.normal(0, s, k)
    return {"u": u, "y": y, "v": v, "sens": v[inside].mean(), "lesions": [],
            "info": {"none": True, "extensive": False}}

case_makers = {
    "dense_outside":     lambda r: make_dense_example(r, in_region=False),
    "dense_in_region":   lambda r: make_dense_example(r, in_region=True),
    "sparse_in_region":  make_sparse_scatter_example,
    "sparse_all_around": make_sparse_all_around,
    "clear":             make_clear,
}

# ---------- build the dataset ----------
# every example gets:
#   "case"  : what kind of example it is (random, dense_outside, ..., clear)
#   "group" : which part of the dataset it came from (main / hard_extra / eval)
# each group has its own seed, so changing one group never changes the others.
synthetic_dataset = []

# group 1 (main): random patients from make_latent_state, seed 123 (rng above)
for n in range(n_examples):
    u, lesions, info = make_latent_state(rng)
    u = u.flatten()                               # flatten to d = 256
    A, v = make_A(rng)                            # this scan's forward operator
    y = A @ u + rng.normal(0, s, k)               # observed data, length k < d
    synthetic_dataset.append({"u": u, "y": y, "v": v, "case": "random", "group": "main",
                              "sens": v[inside].mean(),   # mean visibility in the region
                              "lesions": lesions, "info": info})

# group 2 (hard_extra): extra examples where I think the posterior will fail
n_extra = 10
hard_rng = np.random.default_rng(710)          # separate seed so the original 200 don't change
hard_cases = {
    "sparse_in_region":  make_sparse_scatter_example,
    "sparse_all_around": make_sparse_all_around,
}
for case, make in hard_cases.items():
    for _ in range(n_extra):
        ex = make(hard_rng)
        ex["case"], ex["group"] = case, "hard_extra"
        synthetic_dataset.append(ex)

# group 3 (eval): n_per_case examples of each case (a)-(e), for comparing methods
n_per_case = 10
eval_rng = np.random.default_rng(1201)
for case, make in case_makers.items():
    for _ in range(n_per_case):
        ex = make(eval_rng)
        ex["case"], ex["group"] = case, "eval"
        synthetic_dataset.append(ex)

# ---------- save ----------
# dataset.npz : arrays, one row per example (A is not saved: A = D @ diag(v) @ B)
# lesions.csv : one row per lesion, linked to its example by example_id
# config.json : every setting and seed, so the dataset can be regenerated exactly
import csv, json
from pathlib import Path

out_dir = Path(__file__).resolve().parent

np.savez_compressed(
    out_dir / "dataset.npz",
    example_id=np.arange(len(synthetic_dataset)),
    u=np.array([ex["u"] for ex in synthetic_dataset]),         # (N, d) true latent states
    y=np.array([ex["y"] for ex in synthetic_dataset]),         # (N, k) observed data
    v=np.array([ex["v"] for ex in synthetic_dataset]),         # (N, d) per-pixel visibility
    case=np.array([ex["case"] for ex in synthetic_dataset]),
    group=np.array([ex["group"] for ex in synthetic_dataset]),
    sens=np.array([ex["sens"] for ex in synthetic_dataset]),
    none=np.array([ex["info"]["none"] for ex in synthetic_dataset]),
    extensive=np.array([ex["info"]["extensive"] for ex in synthetic_dataset]),
    B=B, D=D, low_sensitivity_region=low_sensitivity_region,  # fixed parts of the forward model
)

with open(out_dir / "lesions.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["example_id", "faint", "inside", "r0", "c0", "sd", "amp"])
    for i, ex in enumerate(synthetic_dataset):
        for l in ex["lesions"]:
            writer.writerow([i, l["faint"], l["inside"], l["r0"], l["c0"], l["sd"], l["amp"]])

config = {
    "description": "synthetic data from linear forward model y = V B u + eta",
    "grid_size": grid_size, "obs_size": obs_size, "d": d, "k": k, "noise_sd": s,
    "low_sensitivity_region": "((rows - 11.5)/2.5)**2 + ((cols - 7.5)/5.0)**2 <= 1",
    "blur_sd": blur_sd, "v_range_outside": v_range_outside, "v_range_inside": v_range_inside,
    "groups": {"main": {"seed": 123, "n_examples": n_examples},
               "hard_extra": {"seed": 710, "n_per_case": n_extra, "cases": list(hard_cases)},
               "eval": {"seed": 1201, "n_per_case": n_per_case, "cases": list(case_makers)}},
    "numpy_version": np.__version__,
}
with open(out_dir / "config.json", "w") as f:
    json.dump(config, f, indent=2)

# ---------- quick check ----------
from collections import Counter
print("saved to:", out_dir)
print("dataset size:", len(synthetic_dataset))
print("by group:", dict(Counter(ex["group"] for ex in synthetic_dataset)))
print("by case:", dict(Counter(ex["case"] for ex in synthetic_dataset)))