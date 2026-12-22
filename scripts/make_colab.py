"""Writes the two Colab notebooks. The modules of agv_occsim are copied into them, so nothing else has to be uploaded.
colab/observation_model.ipynb  data, training (stage 1 of train_drone_pf.py) and tracking test of the observation model
colab/transition_model.ipynb   the same for the transition model (stage 2); starts from pre.pt of the first one
Run again after a change of the package:  python scripts/make_colab.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("__init__", "lanes", "drone_tracker", "drone_env", "obs_model", "transition", "resampling", "drone_pf")
CELLS = []
md = lambda s: CELLS.append(("markdown", s.strip("\n")))
code = lambda s, title="": CELLS.append(("code", (f"#@title {title}\n" if title else "") + s.strip("\n")))


def cell(i, kind, s):
    c = dict(id=f"cell-{i:02d}", cell_type="markdown" if kind == "markdown" else "code", metadata={}, source=s.splitlines(True))
    if kind != "markdown":
        c.update(execution_count=None, outputs=[])
    if kind == "module":
        c["metadata"] = dict(jupyter=dict(source_hidden=True), collapsed=True)
    return c


def write(name):
    """The cells collected so far as colab/<name>.ipynb; starts the next notebook."""
    nb = dict(cells=[cell(i, *c) for i, c in enumerate(CELLS)], nbformat=4, nbformat_minor=5,
              metadata=dict(accelerator="GPU", colab=dict(provenance=[], gpuType="T4", toc_visible=True),
                            kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python")))
    out = ROOT / "colab" / f"{name}.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out, f"{out.stat().st_size / 1e3:.0f} kB, {len(CELLS)} cells")
    CELLS.clear()


def modules():
    code('import os\nos.makedirs("agv_occsim", exist_ok=True)')
    for m in MODULES:
        CELLS.append(("module", f"%%writefile agv_occsim/{m}.py\n" + (ROOT / "agv_occsim" / f"{m}.py").read_text(encoding="utf-8").rstrip("\n")))


# ---------------------------------------------------------------- cells of both notebooks
TOOLS = """AREA = float(np.prod(env.hi - env.lo))

@torch.no_grad()
def fly(seed, pilot="belief", propose=0, T=300):
    # pilot "belief": the drone follows the estimate. "escort": the drone of the training sequences, which is
    # shown the robot while it is visible and guesses its way while it is not
    pf.propose, gen = propose, torch.Generator(device=dev).manual_seed(seed)
    ob, X, logw, out = env.reset(seed), None, None, []
    for t in range(T):
        if t:
            cmd = follow_command(mean[:2], mean[2:], env.drone) if pilot == "belief" else env.escort()
            ob = env.step(cmd)
        geom = torch.from_numpy(view_geom(env.drone[None], FOV, RES)).to(dev)
        img = torch.from_numpy(ob["image"]).to(dev).movedim(-1, 0)[None].float() / 255
        F, o = net(img)
        if t:
            logw, X = pf.predict(logw, X, gen)
        else:
            X = torch.stack(pf.start_particles(geom, gen), -1)
            logw = torch.full(X.shape[:2], -math.log(pf.n), device=dev)
        logw, X, _ = pf.update(logw, X, F.float(), o.float(), geom, gen)
        w = logw.exp()
        mean = (w[..., None] * X).sum(1)[0].cpu().numpy().astype(float)
        true = torch.tensor(ob["pose"][None, :2], dtype=torch.float32, device=dev)
        nll = -np.logaddexp(math.log(.99) - float(pf.nll_xy(logw, X[..., 0], X[..., 1], true)[0]), math.log(.01 / AREA))
        out.append(dict(image=ob["image"], drone=ob["drone"], pose=ob["pose"][:2], visible=ob["visible"], occluded=ob["occluded"],
                        X=X[0, :, :2].cpu().numpy(), w=w[0].cpu().numpy(), err=np.hypot(*(mean[:2] - ob["pose"][:2])), nll=nll))
    return {k: [a[k] for a in out] if k in ("X", "w") else np.stack([a[k] for a in out]) for k in out[0]}

def film(ep, name, every=3, size=400, wide=24.0):
    from PIL import Image as Im
    frames = []
    for t in range(0, len(ep["err"]), every):
        q, views = ep["drone"][t], []
        for f, img in ((FOV, cv2.resize(ep["image"][t], (size, size), interpolation=cv2.INTER_NEAREST)), (wide, clean.render(q, fov=wide, res=size))):
            px = lambda p: tuple(int(a) for a in ((p[0] - q[0]) / f * size + size / 2, size / 2 - (p[1] - q[1]) / f * size))
            img = np.ascontiguousarray(img)
            for x in ep["X"][t][np.argsort(ep["w"][t])[-256:]]:
                cv2.circle(img, px(x), 2, (30, 60, 255), -1)
            cv2.circle(img, px(ep["pose"][t]), 9, (255, 0, 0), 3)
            if f == wide:
                cv2.rectangle(img, px(q + [-FOV / 2, FOV / 2]), px(q + [FOV / 2, -FOV / 2]), (255, 255, 255), 2)
            views.append(img)
        bar = np.full((28, 2 * size, 3), 255, np.uint8)
        state = "visible" if ep["visible"][t] else "under obstacle" if ep["occluded"][t] else "outside view"
        cv2.putText(bar, f"{t * env.dt:4.1f} s   {state}   error {ep['err'][t]:.2f} m   NLL {ep['nll'][t]:.1f}", (8, 20), 0, .55, (0, 0, 0), 1, cv2.LINE_AA)
        frames.append(Im.fromarray(np.vstack([bar, np.hstack(views)])))
    path = OUT / f"{name}.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 * every * env.dt), loop=0)
    display(Image(data=path.read_bytes(), format="gif"))

def curves(ep, title):
    t, fig, ax = np.arange(len(ep["err"])) * env.dt, *plt.subplots(2, 1, figsize=(10, 4), sharex=True)
    for a, y, l in zip(ax, (ep["err"], ep["nll"]), ("position error (m)", "NLL (nat)")):
        a.plot(t, y); a.set_ylabel(l)
        a.fill_between(t, 0, 1, where=~ep["visible"], transform=a.get_xaxis_transform(), color="0.85", label="robot not visible")
    ax[1].axhline(math.log(AREA), color="k", ls=":", lw=1, label="uniform over the map"); ax[1].legend(fontsize=8)
    ax[1].set_xlabel("s"); ax[0].set_title(title); plt.tight_layout(); plt.show()

def find(ok, n, T=300):
    seeds, s = [], 5000                                    # seeds chosen by the robot's path alone
    while len(seeds) < n:
        s += 1
        if ok(env.hidden_path(s, T)):
            seeds.append(s)
    return seeds

"""
UNSEEN = """def unseen(v):
    n, out = 0, []
    for x in v:
        n = 0 if x else n + 1
        out.append(n * env.dt)
    return np.array(out)

"""
COMES_OUT = """def comes_out(u):
    return not u[:20].any() and (u[:-21] & ~u[1:-20]).any()   # in and out again, at least 2 s before the end

"""

# ---------------------------------------------------------------- 1 observation model
md("""
# 관측 모델 학습과 추적 확인

드론 이미지 한 장에서 **로봇이 어디에 있어 보이는지**(점수 지도)를 배우고, 그 관측 모델을 파티클 필터에 넣어 드론이 로봇을 따라가는지 봅니다.

**실행 방법**
(내 PC에서 Jupyter로 열었다면 1번을 건너뛰고 `Run All`을 누르면 됩니다. 결과는 `runs_obs` 폴더에 저장됩니다.)
1. 메뉴 `런타임 → 런타임 유형 변경 → T4 GPU`를 고릅니다.
2. `런타임 → 모두 실행`을 누릅니다. Google Drive 연결을 물으면 허용합니다(원하지 않으면 1번 셀의 `USE_DRIVE`를 끕니다).

| 순서 | 하는 일 |
|---|---|
| 1~2 | 설정, 코드 준비 |
| 3 | 데이터 만들기 (시뮬레이터가 그림) |
| 4 | 관측 모델 학습 |
| 5 | 이미지 한 장씩 확인 |
| 6 | **가림이 없을 때** 드론이 따라가는지 확인 |
| 7 | **가려졌을 때** 어떻게 되는지 확인 |

연결이 끊기면 다시 `모두 실행`을 누르세요. Drive를 쓰면 만든 데이터와 학습한 곳부터 이어집니다.
""")

md("## 1. 설정")
code("""
USE_DRIVE = True        #@param {type:"boolean"}
#@markdown 데이터
N_TRAIN = 60000         #@param {type:"integer"}
N_VAL = 4000            #@param {type:"integer"}
#@markdown 학습
STEPS = 20000           #@param {type:"integer"}
BATCH = 32              #@param {type:"integer"}
LR = 3e-4               #@param {type:"number"}
WIDTH = 32              #@param {type:"integer"}
#@markdown 확인 (에피소드 하나 = 30초)
EPISODES = 10           #@param {type:"integer"}
RESTART = False         #@param {type:"boolean"}
#@markdown `RESTART`: 이어서 하지 않고 데이터와 학습을 처음부터 다시 합니다.

RES, SEED, EVERY = 64, 0, 500
import os, sys
from pathlib import Path
OUT = Path("runs_obs")
if USE_DRIVE and "google.colab" in sys.modules:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = Path("/content/drive/MyDrive/agv_occsim_obs")
OUT.mkdir(parents=True, exist_ok=True)
import torch
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("저장 위치:", OUT, "| 장치:", torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU (느립니다. 런타임 유형에서 GPU를 고르세요)")
""")

md("## 2. 코드\n프로젝트의 `agv_occsim` 파일을 그대로 옮긴 것입니다. 읽지 않고 실행만 해도 됩니다.")
modules()
code("""
import math, time
import cv2, numpy as np, matplotlib.pyplot as plt
import torch.nn as nn
from IPython.display import Image, display
sys.path.insert(0, os.getcwd())
from agv_occsim.drone_env import DroneEnv, DroneEnvConfig, COLORS, OBSTACLES
from agv_occsim.drone_pf import DronePF, P_OUT, obs_loss_drone, random_frames, view_geom
from agv_occsim.drone_tracker import follow_command
from agv_occsim.obs_model import ObsNet

env = DroneEnv(DroneEnvConfig(res=RES))                   # with image noise
clean = DroneEnv(DroneEnvConfig(res=RES, noise=0.0))      # the noise is added anew in every training step
FOV = env.cfg.fov
print("준비 완료")
""", "불러오기")

md("""
## 3. 데이터

- **입력:** 드론이 지도 위 아무 곳에서나 찍은 6 × 6 m 이미지
- **정답:** 로봇의 참 위치 (사람이 표시하지 않고 시뮬레이터가 알려줌)
- 75%는 로봇이 시야 안, 25%는 시야 밖입니다. 시야 안이라도 **노란 장애물 아래면 보이지 않습니다.**

픽셀 노이즈는 저장하지 않고 학습할 때마다 새로 더합니다.
""")
code("""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

def make(job):
    seed, n = job
    return random_frames(clean, np.random.default_rng([SEED, seed]), n)

def dataset(name, n, first):
    path = OUT / f"{name}_{n}_res{RES}_seed{SEED}.npz"
    if path.exists() and not RESTART:
        print("저장된 데이터 사용:", path.name)
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    t0, jobs = time.time(), [(first + i, min(500, n - 500 * i)) for i in range(math.ceil(n / 500))]
    if os.name == "posix":
        cv2.setNumThreads(1)
        with ProcessPoolExecutor(os.cpu_count(), mp.get_context("fork")) as ex:
            parts = list(ex.map(make, jobs))
    else:
        parts = [make(j) for j in jobs]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **d)
    tmp.replace(path)                                     # never a half-written file under the final name
    print(f"{path.name}: {n}장, {time.time() - t0:.0f}초, {path.stat().st_size / 1e6:.0f} MB")
    return d

def kind(d):
    # 0 visible, 1 under an obstacle, 2 outside the view (centre of the robot)
    p, q = d["pose"], d["geom"][:, :2] + np.array([FOV / 2, -FOV / 2])
    out = np.abs(p - q).max(1) > FOV / 2
    under = ((p[:, None] > OBSTACLES[:, :2]) & (p[:, None] < OBSTACLES[:, 2:])).all(-1).any(1)
    return np.where(out, 2, np.where(under, 1, 0))

train, val = dataset("train", N_TRAIN, 0), dataset("val", N_VAL, 10 ** 6)
KINDS = ("visible", "under obstacle", "outside view")
print("학습 데이터:", {k: f"{(kind(train) == i).mean():.0%}" for i, k in enumerate(KINDS)})
""", "데이터 만들기")
code("""
def pixel(d, i):
    g = d["geom"][i]
    return (d["pose"][i, 0] - g[0]) * g[2], (g[1] - d["pose"][i, 1]) * g[3]

k, fig = kind(val), plt.figure(figsize=(13, 5))
for r in range(3):
    for c, i in enumerate(np.flatnonzero(k == r)[:6]):
        ax = fig.add_subplot(3, 6, 6 * r + c + 1)
        ax.imshow(val["images"][i]); ax.axis("off")
        if r < 2:
            ax.plot(*pixel(val, i), "r+", ms=9)
        if c == 0:
            ax.set_title(KINDS[r], loc="left", fontsize=10)
fig.suptitle("Training images (red cross: true position)"); plt.tight_layout(); plt.show()
""", "데이터 예시")

md("""
## 4. 학습

U-Net이 이미지를 **점수 지도 64 × 64**와 **시야 밖 점수 1개**로 바꿉니다. 손실은 참 위치에 준 확률의 음의 로그입니다.
`train`과 `val`이 함께 내려가면 정상입니다. 손실은 확률 **밀도**로 계산하므로 음수가 될 수 있고, 낮을수록 좋습니다. 보이지 않는 이미지는 위치를 맞힐 수 없어서 어느 값 아래로는 내려가지 않습니다.
""")
code("""
def tensors(d, i, gen=None):
    x = torch.from_numpy(d["images"][i]).to(dev).float()
    x = (x + env.cfg.noise * torch.randn(x.shape, device=dev, generator=gen)).round().clamp(0, 255)
    return x.movedim(-1, 1) / 255, *(torch.from_numpy(d[k][i]).to(dev) for k in ("geom", "pose"))

@torch.no_grad()
def predict(net, d):
    gen, out = torch.Generator(device=dev).manual_seed(0), []
    net.eval()
    for i in np.array_split(np.arange(len(d["pose"])), math.ceil(len(d["pose"]) / 256)):
        x, g, p = tensors(d, i, gen)
        F, o = net(x)
        out.append((F.float(), o.float(), obs_loss_drone(F.float(), o.float(), g, p, FOV)))
    net.train()
    return tuple(torch.cat(a) for a in zip(*out))

torch.manual_seed(SEED)
net_args = dict(width=WIDTH, depth=3)
net = ObsNet(**net_args).to(dev)
opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=1e-4)
amp = dev.type == "cuda"
scaler = torch.amp.GradScaler(dev.type, enabled=amp)
rng, state, start, log, run = np.random.default_rng(SEED), OUT / f"state_width{WIDTH}.pt", 0, [], []
if state.exists() and not RESTART:
    ck = torch.load(state, map_location=dev, weights_only=False)
    net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
    start, log = ck["step"], ck["log"]
    rng = np.random.default_rng([SEED, start])
    print(f"{start}스텝부터 이어서 학습합니다.")
t0 = time.time()
for step in range(start + 1, STEPS + 1):
    x, g, p = tensors(train, rng.integers(len(train["pose"]), size=BATCH))
    with torch.autocast(dev.type, enabled=amp):
        F, o = net(x)
    loss = obs_loss_drone(F.float(), o.float(), g, p, FOV).mean()
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(net.parameters(), 5.0)
    scaler.step(opt)
    scaler.update()
    run.append(loss.detach())
    if step % EVERY == 0 or step == STEPS:
        log.append((step, float(torch.stack(run).mean()), float(predict(net, val)[2].mean())))
        run, left = [], (time.time() - t0) / (step - start) * (STEPS - step)
        print(f"step {step}/{STEPS}  train {log[-1][1]:.3f}  val {log[-1][2]:.3f}  남은 시간 약 {left / 60:.1f}분", flush=True)
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), step=step, log=log), state)
# same format as pre.pt of scripts/train_drone_pf.py: --init pre.pt goes on with stage 2
torch.save(dict(state_dict=net.state_dict(), net_args=net_args, args=dict(res=RES, steps=STEPS)), OUT / "pre.pt")
net.eval()
a = np.array(log)
plt.figure(figsize=(6, 3)); plt.plot(a[:, 0], a[:, 1], label="train"); plt.plot(a[:, 0], a[:, 2], label="val")
plt.xlabel("step"); plt.ylabel("single-frame loss (nat)"); plt.legend(); plt.show()
print("저장:", OUT / "pre.pt")
""", "학습")

md("""
## 5. 이미지 한 장으로 확인

- **보일 때:** 점수가 가장 높은 칸이 참 위치와 얼마나 가까운가? (한 칸은 약 9 cm)
- **안 보일 때:** 로봇이 있다고 착각하지 않는가?
- **장애물 위의 점수가 고른가?** 노란색 안에서는 어디나 똑같이 모르므로 점수도 같아야 합니다. 필터는 매 스텝 점수를 곱하기 때문에, 한 장에서는 작은 얼룩도 가려진 몇 초 동안 쌓여 입자를 엉뚱한 곳에 모읍니다.
""")
code("""
F, o, fl = predict(net, val)
pf = DronePF(net, FOV, dt=env.dt).to(dev).eval()
seen = pf.sees_robot(F, o).cpu().numpy()
cell = F.flatten(1).argmax(1).cpu().numpy()
u = np.stack([pixel(val, i) for i in range(len(cell))])
err = np.hypot(cell % RES + 0.5 - u[:, 0], cell // RES + 0.5 - u[:, 1]) * FOV / RES
v = k == 0
print(f"보일 때: 위치 오차 중앙값 {np.median(err[v]) * 100:.1f} cm, 95% {np.quantile(err[v], .95) * 100:.1f} cm, 20 cm 이내 {(err[v] < .2).mean():.1%}")
print(f"'보인다'고 판단한 비율: 실제로 보임 {seen[v].mean():.1%} (100%에 가까워야 함) | 장애물 아래 {seen[k == 1].mean():.1%}, 시야 밖 {seen[k == 2].mean():.1%} (0%에 가까워야 함)")

yellow = np.all(np.abs(val["images"].astype(int) - np.array(COLORS["obstacle"])) < 3, -1)      # val images are stored without noise
many = (k != 0) & (yellow.sum((1, 2)) > 200)
spread = float(np.median([F[i].cpu().numpy()[yellow[i]].std() for i in np.flatnonzero(many)]))
print(f"장애물 위 점수의 얼룩(표준편차, 중앙값): {spread:.3f} (0에 가까워야 함). 같은 자리를 5초 보면 약 {50 * spread:.1f}까지 쌓일 수 있음")
gap = float(np.median([abs(float(F[i].cpu()[torch.from_numpy(yellow[i])].mean() - o[i])) for i in np.flatnonzero(many)]))
print(f"장애물 위 점수와 시야 밖 점수의 차이(중앙값): {gap:.3f} (0에 가까워야 함: 둘 다 '여기 있어도 안 보임')")

def prob(F, o):
    # probability of every cell; what is missing to 1 is "outside the view"
    lo = o + math.log(P_OUT / (1 - P_OUT) * RES * RES)
    return torch.softmax(torch.cat([F.flatten(1), lo[:, None]], 1), 1)

P = prob(F, o).cpu().numpy()
fig = plt.figure(figsize=(13, 5.4))
for r in range(3):
    for c, i in enumerate(np.flatnonzero(k == r)[:3]):
        for j in range(2):
            ax = fig.add_subplot(3, 6, 6 * r + 2 * c + j + 1)
            ax.imshow(val["images"][i] if j == 0 else P[i, :-1].reshape(RES, RES), cmap="viridis"); ax.axis("off")
            if r < 2:
                ax.plot(*pixel(val, i), "r+", ms=9)
            ax.set_title(KINDS[r] if j == 0 else f"P(outside) = {P[i, -1]:.2f}", fontsize=9)
fig.suptitle("Image and predicted probability map (each map has its own colour scale)"); plt.tight_layout(); plt.show()
""", "한 장씩 확인")

md("""
## 6. 가림이 없을 때 따라가는가

이제 관측 모델을 **파티클 필터(입자 256개)**에 넣습니다. 드론은 참 위치를 모르고, **필터의 추정 위치를 따라** 날아갑니다.
전이 모델은 아직 학습하지 않은 초깃값(속력 0.05 m/s, 방향 0.1 rad의 무작위 변화)입니다.

**영상 보는 법:** 왼쪽은 드론이 찍은 이미지, 오른쪽은 주변 24 m입니다. 파란 점 = 입자, 빨간 원 = 로봇의 참 위치, 흰 사각형 = 드론의 시야.
""")
code("""
""" + TOOLS + """open_seeds = find(lambda u: not u.any(), EPISODES)
runs = [fly(s) for s in open_seeds]
e, vis = np.stack([r["err"] for r in runs]), np.stack([r["visible"] for r in runs])
print(f"가림 없는 {EPISODES}회 x 30초: 로봇이 보인 시간 {vis.mean():.1%}, 위치 오차 평균 {e.mean() * 100:.1f} cm, 끝까지 따라간 횟수 {(e[:, -1] < .5).sum()}/{EPISODES}")
film(runs[0], "open"); curves(runs[0], "No occlusion")
""", "가림 없는 추적")

md("""
## 7. 가려졌을 때

**이 단계에서 잘 되는 것이 목표는 아닙니다.** 가려진 동안의 움직임은 전이 모델이 맡는데, 아직 학습하지 않았기 때문입니다. 확인할 것은 세 가지입니다.

1. 가려지면 입자가 **장애물 아래에서 퍼지는가?** 보이는 도로 위의 입자는 사라져야 합니다.
   입자가 퍼지지 않고 한쪽으로 몰리면 5번의 "점수 얼룩"이 원인 중 하나일 수 있습니다. 학습량을 늘렸을 때 줄어드는지 보세요. 필터까지 함께 학습하는 3단계는 이런 쌓이는 오차까지 손실에 넣습니다.
2. 가려진 시간에 따라 NLL이 **얼마나 빨리 나빠지는가?** 전이 모델을 학습한 뒤 비교할 기준입니다.
3. 다시 보였을 때 **되찾는가?**
""")
code("""
""" + COMES_OUT + """hid_seeds = find(comes_out, EPISODES)
hidden = {name: [fly(s, *a) for s in hid_seeds] for name, a in
          {"belief": ("belief", 0), "escort": ("escort", 0), "escort+proposer": ("escort", 32)}.items()}
film(hidden["belief"][0], "hidden"); curves(hidden["belief"][0], "Occlusion, drone follows the estimate")
""", "가려진 추적")
code("""
""" + UNSEEN + """BINS, name = ((0, 2), (2, 5), (5, 10), (10, 99)), {"belief": "추정 위치를 따라감", "escort": "데이터용 비행", "escort+proposer": "데이터용 비행 + proposer"}
print("가려진 시간별 NLL (낮을수록 좋음, 지도 전체에 고르게 퍼진 belief = %.1f, 최대 = %.1f)" % (math.log(AREA), math.log(100 * AREA)))
for m, rs in hidden.items():
    n, s, v = (np.concatenate(a) for a in ([r["nll"] for r in rs], [unseen(r["visible"]) for r in rs], [r["visible"] for r in rs]))
    row = [f"보임 {n[v].mean():.2f}"] + [f"{a}~{b}초 {n[(s > a + .01) & (s <= b + .01)].mean():.2f}" if ((s > a + .01) & (s <= b + .01)).any() else f"{a}~{b}초 -" for a, b in BINS]
    back = [r["err"][t + 5] < .5 for r in rs for t in range(20, len(r["err"]) - 5) if r["visible"][t] and not r["visible"][t - 20:t].any()]
    print(f"{name[m]:<18} | " + " | ".join(row) + f" | 2초 넘게 놓친 뒤 다시 보임 {len(back)}번, 0.5초 뒤 되찾음 {sum(back)}번")
""", "가려진 시간별 결과")
code("""
r = max(hidden["escort+proposer"], key=lambda r: (unseen(r["visible"])[:-1] * r["visible"][1:]).max())   # longest loss that ended
film(r, "reappear"); curves(r, "Occlusion, escort flight with proposer")
""", "다시 보이는 순간")

md("""
## 다음 단계

`pre.pt`가 학습된 관측 모델입니다. 이어서 전이 모델(2단계)을 학습하는 `transition_model.ipynb`가 같은 Drive 폴더에서 이 파일을 읽습니다.
""")
code("""
DOWNLOAD = False   #@param {type:"boolean"}
if DOWNLOAD and "google.colab" in sys.modules:
    from google.colab import files
    files.download(str(OUT / "pre.pt"))
print("결과 폴더:", OUT, sorted(p.name for p in OUT.iterdir()))
""", "pre.pt 내려받기 (Drive를 쓰지 않을 때)")
write("observation_model")


# ---------------------------------------------------------------- 2 transition model
md("""
# 전이 모델 학습 (2단계)

로봇이 **가려진 동안 어떻게 움직이는지**를 배웁니다. 1단계에서 학습한 관측 모델(`pre.pt`)은 **고정**하고, 전이 모델(약 1,200개 파라미터)만 학습합니다.

**실행 방법**
(내 PC에서 Jupyter로 열었다면 1번을 건너뛰고 `Run All`을 누르면 됩니다. 결과는 `runs_obs` 폴더에 저장됩니다.)
1. 메뉴 `런타임 → 런타임 유형 변경 → T4 GPU`를 고릅니다.
2. `런타임 → 모두 실행`을 누릅니다. 1단계와 **같은 Google Drive**를 연결하면 `agv_occsim_obs/pre.pt`를 자동으로 읽습니다. 파일이 없으면 올리라는 버튼이 나옵니다.

| 순서 | 하는 일 |
|---|---|
| 1~2 | 설정, 코드와 관측 모델 준비 |
| 3 | 데이터 만들기 (30초짜리 연속 비행) |
| 4 | 전이 모델 학습 |
| 5 | 가려진 시간별 NLL: 학습 전과 후, 점수 얼룩의 영향 |
| 6 | 무엇을 배웠나: 속력별 움직임 |
| 7 | 드론이 직접 날 때: 학습 전과 후 |

연결이 끊기면 다시 `모두 실행`을 누르세요. Drive를 쓰면 만든 데이터와 학습한 곳부터 이어집니다.
""")

md("## 1. 설정")
code("""
USE_DRIVE = True        #@param {type:"boolean"}
#@markdown 데이터 (시퀀스 하나 = 30초 = 이미지 300장)
N_TRAIN = 512           #@param {type:"integer"}
N_VAL = 64              #@param {type:"integer"}
#@markdown 학습
STEPS = 1500            #@param {type:"integer"}
BATCH = 16              #@param {type:"integer"}
LR = 1e-3               #@param {type:"number"}
HID_WEIGHT = 2.0        #@param {type:"number"}
#@markdown 확인 (에피소드 하나 = 30초)
EPISODES = 10           #@param {type:"integer"}
RESTART = False         #@param {type:"boolean"}
#@markdown `RESTART`: 이어서 하지 않고 데이터와 학습을 처음부터 다시 합니다.

RES, SEED, SEQ = 64, 0, 300
EVERY = 50
LIMITS, KDE_START = (2, 5, 10, 0), 1.0     # training in four parts: longest time unseen that counts (s, 0 = any), first kernel (m)
import os, sys
from pathlib import Path
OUT = Path("runs_obs")
if USE_DRIVE and "google.colab" in sys.modules:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = Path("/content/drive/MyDrive/agv_occsim_obs")
OUT.mkdir(parents=True, exist_ok=True)
if not (OUT / "pre.pt").exists() and "google.colab" in sys.modules:
    from google.colab import files
    print("1단계에서 만든 pre.pt를 올려 주세요.")
    (OUT / "pre.pt").write_bytes(next(iter(files.upload().values())))
assert (OUT / "pre.pt").exists(), f"{OUT / 'pre.pt'}가 없습니다. observation_model.ipynb를 먼저 실행하세요."
import torch
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("저장 위치:", OUT, "| 장치:", torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU (느립니다. 런타임 유형에서 GPU를 고르세요)")
""")

md("## 2. 코드와 관측 모델\n프로젝트의 `agv_occsim` 파일을 그대로 옮긴 것입니다. 읽지 않고 실행만 해도 됩니다.")
modules()
code("""
import copy, hashlib, math, time
import cv2, numpy as np, matplotlib.pyplot as plt
import torch.nn as nn
from IPython.display import Image, display
sys.path.insert(0, os.getcwd())
from agv_occsim.drone_env import DroneEnv, DroneEnvConfig, COLORS
from agv_occsim.drone_pf import DronePF, curriculum, dpf_loss, make_sequence, save_drone_pf, unseen_steps, until_lost, view_geom
from agv_occsim.drone_tracker import follow_command
from agv_occsim.obs_model import ObsNet

env = DroneEnv(DroneEnvConfig(res=RES))                   # with image noise
clean = DroneEnv(DroneEnvConfig(res=RES, noise=0.0))      # images are stored without noise, it is added when they are loaded
FOV = env.cfg.fov
pre = torch.load(OUT / "pre.pt", map_location=dev, weights_only=False)
net_args = pre["net_args"]
net = ObsNet(**net_args)
net.load_state_dict(pre["state_dict"])
pf = DronePF(net, FOV, dt=env.dt).to(dev).eval()
pf.requires_grad_(False)                                  # the observation model stays as it is
pf.trans.requires_grad_(True)
before = copy.deepcopy(pf.trans).requires_grad_(False)    # hand-set start, for the comparison
print(f"관측 모델: {sum(p.numel() for p in net.parameters()):,}개 파라미터 (고정) | 전이 모델: {sum(p.numel() for p in pf.trans.parameters()):,}개 (학습)")
""", "불러오기")

md("""
## 3. 데이터

- **시퀀스:** 드론이 로봇 바로 위에서 출발해 30초 동안 나는 비행입니다. 80%는 로봇이 장애물 아래로 들어갔다가 나옵니다. 로봇은 실제처럼 **도로를 따라** 움직입니다.
- **필터가 받는 것:** 이미지와 드론 자신의 위치
- **정답(손실에만 사용):** 로봇의 참 위치. 속도, 경로, 지도는 필터에 주지 않습니다.

관측 모델이 고정이므로 점수 지도는 **한 번만 계산해 두고** 학습 내내 다시 씁니다.
""")
code("""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
KEYS = ("images", "geom", "pose", "hidden")

def make(job):
    seed, n = job
    rng = np.random.default_rng([SEED, 7, seed])
    s = [make_sequence(clean, rng, SEQ) for _ in range(n)]
    return {k: np.stack([x[k] for x in s]) for k in KEYS}

def dataset(name, n, first):
    path = OUT / f"seq_{name}_{n}x{SEQ}_res{RES}_seed{SEED}.npz"
    if path.exists() and not RESTART:
        print("저장된 데이터 사용:", path.name)
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    t0, jobs = time.time(), [(first + i, min(8, n - 8 * i)) for i in range(math.ceil(n / 8))]
    if os.name == "posix":
        cv2.setNumThreads(1)
        with ProcessPoolExecutor(os.cpu_count(), mp.get_context("fork")) as ex:
            parts = list(ex.map(make, jobs))
    else:
        parts = [make(j) for j in jobs]
    d = {k: np.concatenate([p[k] for p in parts]) for k in KEYS}
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **d)
    tmp.replace(path)                                     # never a half-written file under the final name
    print(f"{path.name}: {n}개, {time.time() - t0:.0f}초, {path.stat().st_size / 1e6:.0f} MB")
    return d

train, val = dataset("train", N_TRAIN, 0), dataset("val", N_VAL, 10 ** 6)
print(f"로봇이 보이지 않는 시간: 학습 {train['hidden'].mean():.0%}, 검증 {val['hidden'].mean():.0%}")
""", "데이터 만들기")
code("""
@torch.no_grad()
def scored(d, even=False):
    # score maps of all images. even: where the image does not show the robot, every obstacle pixel gets the score of
    # "outside the view", which is what a perfect observation model would answer
    gen, (n, T) = torch.Generator(device=dev).manual_seed(SEED), d["hidden"].shape
    maps, outside = torch.empty(n, T, RES, RES, dtype=torch.float16, device=dev), torch.empty(n, T, device=dev)
    for i in range(n):
        raw = torch.from_numpy(d["images"][i]).to(dev).float()
        x = (raw + env.cfg.noise * torch.randn(raw.shape, device=dev, generator=gen)).round().clamp(0, 255)
        F, o = net(x.movedim(-1, 1) / 255)
        F, o = F.float(), o.float()
        if even:
            yellow = ((raw - torch.tensor(COLORS["obstacle"], device=dev)).abs() < 3).all(-1)
            F = torch.where(yellow & ~pf.sees_robot(F, o)[:, None, None], o[:, None, None], F)
        maps[i], outside[i] = F, o
    return dict(F=maps, outside=outside, **{k: torch.from_numpy(d[k]).to(dev) for k in ("geom", "pose", "hidden")})

t0 = time.time()
TR, VA, VA_EVEN = scored(train), scored(val), scored(val, even=True)
truth = train["pose"][..., :2].copy()                     # for section 6
del train
print(f"점수 지도 계산 완료 ({time.time() - t0:.0f}초)")
""", "점수 지도 계산")

md("""
## 4. 학습

전이 모델의 입력은 입자의 **속력** 하나입니다. 출력은 세 가지입니다.

| 출력 | 뜻 |
|---|---|
| μ | 0.1초 동안 속력이 평균적으로 얼마나 변하나 |
| σ_s | 속력 변화가 얼마나 들쭉날쭉한가 |
| σ_h | 방향이 얼마나 꺾이나 |

**손실**은 필터를 끝까지 돌린 뒤 참 위치에 준 확률의 음의 로그(belief의 NLL)입니다. 보이지 않는 순간은 `HID_WEIGHT`배로 셉니다.

**쉬운 것부터** 네 구간으로 나눠 배웁니다: 가려진 지 2초까지 → 5초까지 → 10초까지 → 전부. 구간이 바뀌면 문제가 달라지므로 `train` 값이 갑자기 뛰어도 정상입니다. **`val`은 항상 전체 시간으로** 재므로 이 값을 보세요. 가장 좋은 `val`의 모델을 저장합니다.
""")
code("""
AREA = float(np.prod(env.hi - env.lo))
BINS = ((0, 2), (2, 5), (5, 10), (10, 99))

@torch.no_grad()
def evaluate(D, trans):
    # NLL with 1 % of the probability spread evenly over the map: one lost robot cannot decide the mean
    keep, pf.trans, out = pf.trans, trans, []
    gen = torch.Generator(device=dev).manual_seed(0)
    for i in torch.arange(len(D["pose"]), device=dev).split(32):
        r = pf(None, D["geom"][i], D["pose"][i], gen, F=D["F"][i].float(), outside=D["outside"][i])
        out.append((-torch.logaddexp(math.log(.99) - r["nll"], torch.tensor(math.log(.01 / AREA), device=dev)), r["err"]))
    pf.trans = keep
    nll, err = (torch.cat(a) for a in zip(*out))
    hid, sec = D["hidden"], unseen_steps(D["hidden"]) * env.dt
    pick = lambda x, m: float(x[m].mean()) if m.any() else math.nan
    return dict(all=float(nll.mean()), seen=pick(nll, ~hid), bins=[pick(nll, (sec > a + .01) & (sec <= b + .01)) for a, b in BINS],
                err=[pick(err, (sec > a + .01) & (sec <= b + .01)) for a, b in BINS])

torch.manual_seed(SEED)
opt = torch.optim.AdamW(pf.trans.parameters(), LR, weight_decay=1e-4)
rng, gen = np.random.default_rng(SEED), torch.Generator(device=dev).manual_seed(SEED)
tag = hashlib.md5((OUT / "pre.pt").read_bytes()).hexdigest() + f"_{STEPS}_{BATCH}_{LR}_{HID_WEIGHT}_{N_TRAIN}_{N_VAL}"
state, start, log, run = OUT / "state_trans.pt", 0, [], []
ck = torch.load(state, map_location=dev, weights_only=False) if state.exists() and not RESTART else None
if ck and ck["tag"] == tag:
    pf.trans.load_state_dict(ck["trans"]); opt.load_state_dict(ck["opt"])
    start, log, best = ck["step"], ck["log"], ck["best"]
    rng, gen = np.random.default_rng([SEED, start]), gen.manual_seed(SEED + start)
    print(f"{start}스텝부터 이어서 학습합니다.")
else:
    if ck:
        print("관측 모델이나 설정이 바뀌어 처음부터 학습합니다.")
    v = evaluate(VA, pf.trans)["all"]
    log, best = [(0, math.nan, v)], (v, 0, copy.deepcopy(pf.trans.state_dict()))
    print(f"학습 전 val {v:.3f}")

t0, frames, was, skipped = time.time(), 0, None, 0
for step in range(start + 1, STEPS + 1):
    sec, sd = curriculum(step, STEPS, LIMITS, KDE_START, pf.kde_sd)
    if (sec, sd) != was:
        was = sec, sd
        print(f"[{step}스텝부터] 가려진 시간 {f'{sec}초까지' if sec else '전부'}, NLL 커널 {sd:.2f} m", flush=True)
    i = torch.from_numpy(rng.choice(len(TR["pose"]), BATCH, replace=len(TR["pose"]) < BATCH)).to(dev)
    use = until_lost(TR["hidden"][i], round(sec / env.dt))
    T = max(int(use.sum(1).max()), 2)                     # later frames count in no sequence
    r = pf(None, TR["geom"][i, :T], TR["pose"][i, :T], gen, F=TR["F"][i, :T].float(), outside=TR["outside"][i, :T], kde_sd=sd)
    loss = dpf_loss(r, TR["hidden"][i, :T], HID_WEIGHT, use=use[:, :T])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(pf.trans.parameters(), 5.0)
    if torch.isfinite(norm):
        opt.step()
    else:
        skipped += 1
    run.append(loss.detach()); frames += T
    if step % EVERY == 0 or step == STEPS:
        v = evaluate(VA, pf.trans)["all"]
        log.append((step, float(torch.stack(run).mean()), v))
        if v < best[0]:
            best = v, step, copy.deepcopy(pf.trans.state_dict())
        run, left = [], (time.time() - t0) / frames * SEQ * (STEPS - step)
        print(f"step {step}/{STEPS}  train {log[-1][1]:.3f}  val {v:.3f}  남은 시간 최대 {left / 60:.0f}분", flush=True)
        torch.save(dict(trans=pf.trans.state_dict(), opt=opt.state_dict(), step=step, log=log, best=best, tag=tag), state)
if skipped:
    print(f"기울기가 유한하지 않아 건너뛴 스텝: {skipped}")
pf.trans.load_state_dict(best[2])
pf.trans.requires_grad_(False)
after = pf.trans
# same format as trans.pt of scripts/train_drone_pf.py: --init trans.pt goes on with stage 3
save_drone_pf(OUT / "trans.pt", pf, net_args, RES, stage="trans", step=best[1], metrics=dict(nll_capped=best[0]))
a = np.array(log)
fig, ax = plt.subplots(1, 2, figsize=(11, 3))
ax[0].plot(a[:, 0], a[:, 1]); ax[0].set_title("train (changes with the part)")
ax[1].plot(a[:, 0], a[:, 2], color="C1"); ax[1].axhline(a[0, 2], color="k", ls=":", lw=1, label="before training"); ax[1].legend(); ax[1].set_title("val, all times")
for x in ax:
    x.set_xlabel("step"); x.set_ylabel("NLL (nat)")
    for k in range(1, len(LIMITS)):
        x.axvline(STEPS * k / len(LIMITS), color="0.8", lw=1)
plt.tight_layout(); plt.show()
print(f"val NLL: 학습 전 {log[0][2]:.3f} → 가장 좋을 때 {best[0]:.3f} ({best[1]}스텝)" + ("" if best[1] else "  ※ 나아지지 않았습니다. 이 결과를 알려 주세요."))
print("저장:", OUT / "trans.pt")
if dev.type == "cuda":
    print(f"GPU 메모리 최대 사용량: {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")
""", "학습")

md("""
## 5. 가려진 시간별 NLL

검증용 비행(드론의 길이 정해져 있음)에서 네 경우를 비교합니다. 같은 이미지이므로 차이는 모델에서만 나옵니다.

- **학습 전 → 학습 후:** 전이 모델이 얼마나 도움이 됐나
- **학습된 점수 → 고른 점수:** 관측 모델의 **점수 얼룩**이 얼마나 해로운가. "고른 점수"는 로봇이 안 보일 때 장애물 위의 점수를 전부 같게 만든 것입니다. 시험용이고 실제 필터에는 쓰지 않습니다. 이 차이가 크면 3단계(관측·전이 함께 학습)에서 줄여야 할 몫입니다.
""")
code("""
RESULT = {(t, s): evaluate(D, m) for t, m in (("학습 전", before), ("학습 후", after)) for s, D in (("학습된 점수", VA), ("고른 점수", VA_EVEN))}
print("NLL (낮을수록 좋음, 지도 전체에 고르게 퍼진 belief = %.1f, 최대 = %.1f)" % (math.log(AREA), math.log(100 * AREA)))
for (t, s), r in RESULT.items():
    print(f"{t}, {s:<6} | 전체 {r['all']:6.2f} | 보임 {r['seen']:6.2f} | " + " | ".join(f"{a}~{b}초 {x:6.2f}" for (a, b), x in zip(BINS, r["bins"])))
print("\\n추정 위치의 평균 오차 (m)")
for (t, s), r in RESULT.items():
    print(f"{t}, {s:<6} | " + " | ".join(f"{a}~{b}초 {x:5.2f}" for (a, b), x in zip(BINS, r["err"])))
""", "학습 전과 후")
code("""
@torch.no_grad()
def by_turn(D, trans):
    # NLL of the unseen steps, split by how far the robot has turned since it was last seen (> 0.5 rad, about 30 degrees)
    keep, pf.trans, gen = pf.trans, trans, torch.Generator(device=dev).manual_seed(0)
    nll = torch.cat([pf(None, D["geom"][i], D["pose"][i], gen, F=D["F"][i].float(), outside=D["outside"][i])["nll"]
                     for i in torch.arange(len(D["pose"]), device=dev).split(32)]).cpu().numpy()
    pf.trans = keep
    nll = -np.logaddexp(math.log(.99) - nll, math.log(.01 / AREA))
    p, sec = D["pose"][..., :2].cpu().numpy(), (unseen_steps(D["hidden"]) * env.dt).cpu().numpy()
    v = np.diff(p, axis=1, append=2 * p[:, -1:] - p[:, -2:-1])
    head = np.unwrap(np.arctan2(v[..., 1], v[..., 0]), axis=1)
    last = np.maximum.accumulate(np.where(sec == 0, np.arange(sec.shape[1]), 0), axis=1)     # step at which it was last seen
    turn, most = np.abs(head - np.take_along_axis(head, last, 1)), np.zeros_like(head)
    for t in range(1, head.shape[1]):
        most[:, t] = np.where(sec[:, t] > 0, np.maximum(most[:, t - 1], turn[:, t]), 0)
    for name, m in (("직진만", most <= .5), ("꺾은 뒤", most > .5)):
        row = [(f"{nll[k].mean():6.2f}" if k.any() else "     -") + f" ({(k.any(1)).sum()}회)" for a, b in BINS for k in [m & (sec > a + .01) & (sec <= b + .01)]]
        print(f"  {name:<5} | " + " | ".join(f"{a}~{b}초 {x}" for (a, b), x in zip(BINS, row)))

for t, m in (("학습 전", before), ("학습 후", after)):
    print(t); by_turn(VA, m)
""", "가려진 뒤 꺾었는가 (괄호: 비행 수)")

md("""
## 6. 무엇을 배웠나

주황색은 학습한 모델, 점선은 학습 전, 파란 점은 시뮬레이터의 실제 움직임입니다. 파란 점은 비교용이고 **학습에는 쓰지 않았습니다.**

정확히 겹치지 않아도 됩니다. 실제 로봇은 대부분 직진하다가 모퉁이에서만 크게 꺾지만, 이 모델은 매 순간 조금씩 꺾이는 것으로 흉내 내기 때문입니다. 로봇이 달리지 않는 속력 구간의 곡선은 배울 근거가 적어 의미가 없습니다.
""")
code("""
d = np.diff(truth, axis=1) / env.dt
speed, head = np.hypot(d[..., 0], d[..., 1]), np.arctan2(d[..., 1], d[..., 0])
s0, ds = speed[:, :-1].ravel(), np.diff(speed, axis=1).ravel()
dh = ((np.diff(head, axis=1) + np.pi) % (2 * np.pi) - np.pi).ravel()
edges = np.arange(0.1, 1.65, 0.1)
rows = [(s0[m].mean(), ds[m].mean(), ds[m].std(), dh[m].std()) for a, b in zip(edges[:-1], edges[1:]) for m in [(s0 >= a) & (s0 < b)] if m.sum() > 200]
real = np.array(rows).reshape(-1, 4)
grid = torch.linspace(0, 1.6, 100, device=dev)
fig, ax = plt.subplots(1, 4, figsize=(15, 3))
ax[0].hist(s0, 60, color="0.6"); ax[0].set_title("true speed of the robot")
with torch.no_grad():
    for m, st in ((before, "k:"), (after, "C1-")):
        mu, sd = m.change(grid)
        for a, y in zip(ax[1:], (mu, sd[:, 0], sd[:, 1])):
            a.plot(grid.cpu(), y.cpu(), st, label="before" if m is before else "learned")
for j, name in enumerate(("mean speed change (m/s)", "sd of speed change (m/s)", "sd of turn (rad)")):
    ax[j + 1].plot(real[:, 0], real[:, j + 1], "C0o", ms=4, label="simulator"); ax[j + 1].set_title(name + " per 0.1 s", fontsize=10)
for a in ax:
    a.set_xlabel("speed (m/s)")
ax[1].legend(); plt.tight_layout(); plt.show()
""", "배운 움직임")

md("""
## 7. 드론이 직접 날 때

1단계 노트북 7번과 **같은 에피소드**입니다. 드론은 필터의 추정 위치를 따라가므로, 추정이 좋아지면 다시 볼 기회도 늘어납니다.

**영상 보는 법:** 왼쪽은 드론이 찍은 이미지, 오른쪽은 주변 24 m입니다. 파란 점 = 입자, 빨간 원 = 로봇의 참 위치, 흰 사각형 = 드론의 시야.
""")
code(TOOLS + UNSEEN + COMES_OUT + """
hid_seeds, flights = find(comes_out, EPISODES), {}
for t, m in (("학습 전", before), ("학습 후", after)):
    pf.trans = m
    for pilot, p in (("belief", "추정 위치를 따라감"), ("escort", "데이터용 비행")):
        flights[t, p] = [fly(s, pilot) for s in hid_seeds]
pf.trans = after
print("가려진 시간별 NLL (낮을수록 좋음)")
for (t, p), rs in flights.items():
    n, s, v = (np.concatenate(a) for a in ([r["nll"] for r in rs], [unseen(r["visible"]) for r in rs], [r["visible"] for r in rs]))
    row = [f"{a}~{b}초 " + (f"{n[m].mean():.2f}" if m.any() else "-") for a, b in BINS for m in [(s > a + .01) & (s <= b + .01)]]
    back = [r["err"][k + 5] < .5 for r in rs for k in range(20, len(r["err"]) - 5) if r["visible"][k] and not r["visible"][k - 20:k].any()]
    print(f"{t}, {p} | 보인 시간 {v.mean():.0%} | " + " | ".join(row) + f" | 2초 넘게 놓친 뒤 다시 보임 {len(back)}번, 0.5초 뒤 되찾음 {sum(back)}번")
""", "학습 전과 후 비행")
code("""
for t, name, title in (("학습 전", "trans_before", "Before training"), ("학습 후", "trans_after", "After training")):
    r = flights[t, "추정 위치를 따라감"][0]
    print(t); film(r, name); curves(r, title + ", drone follows the estimate")
""", "같은 에피소드 비교")
code("""
pf.trans, back = after, {}
for M in (0, 32):                                         # particles per step drawn from the score map (not trained yet)
    rs = [fly(s, "escort", M) for s in hid_seeds]
    k = [(r, t) for r in rs for t in range(20, len(r["err"]) - 10) if r["visible"][t] and not r["visible"][t - 20:t].any()]
    ok = sum(r["err"][t + 10] < .5 for r, t in k)
    nll = np.mean([r["nll"][t + 10] for r, t in k]) if k else math.nan
    print(f"proposer {M:>2}개: 2초 넘게 놓친 뒤 다시 보임 {len(k)}번, 1초 뒤 되찾음 {ok}번, 그때 NLL {nll:.2f}")
    back[M] = rs
if k:
    i = max((back[0][j]["err"][t + 10], j) for j, r in enumerate(rs) for q, t in k if q is r)[1]     # worst without proposer
    for M in (0, 32):
        print(f"proposer {M}개"); film(back[M][i], f"proposer_{M}")
pf.propose = 0
""", "proposer를 켜면 다시 모이는가")
md("""
### 드론에서 먼 입자가 부당하게 사라지는가

로봇이 안 보일 때 "이 장애물 아래"와 "시야 밖"은 **이미지로 구별할 수 없으므로** 점수가 같아야 합니다. 조금이라도 다르면 그 차이가 매 스텝 쌓여 한쪽 입자가 사라지고, 드론은 남은 입자를 따라가며 그것을 더 굳힙니다. 드론이 추정을 따라가는 비행에서 비교합니다.

- **지금:** 학습된 점수 그대로
- **작은 차이 무시:** 시야 밖 점수와 0.5(또는 1.0)보다 적게 다르면 같은 것으로 봄. 실제 필터에 쓸 수 있는 방법
- **고른 점수:** 이상적인 경우(시험용)

"시야 밖 입자"의 비율이 **고른 점수보다 훨씬 작으면** 부당하게 사라지는 것입니다. 보이는 도로와 잔디 위의 입자가 사라지는 것은 정상입니다.
로봇이 잠깐 다시 보이면 가려진 시간을 0부터 다시 세므로, 이미 놓친 비행이 0~2초에 섞여 값이 커질 수 있습니다.
""")
code("""
color = torch.tensor(COLORS["obstacle"], device=dev).float()
gaps = []
for i in range(len(val["pose"])):
    j = np.flatnonzero(val["hidden"][i])[::10]
    y = (torch.from_numpy(val["images"][i][j]).to(dev).float() - color).abs().amax(-1) < 3
    F, o = VA["F"][i][j].float(), VA["outside"][i][j]
    ok = (y.sum((1, 2)) > 200) & ~pf.sees_robot(F, o)
    gaps += [float(f[m].mean() - q) for f, m, q in zip(F[ok], y[ok], o[ok])]
print(f"장애물 점수 - 시야 밖 점수: 평균 {np.mean(gaps):+.3f}, 표준편차 {np.std(gaps):.3f}  (한 스텝. 10초면 평균의 100배가 쌓임. +면 시야 밖 입자가 사라짐)")

learned_net = net
@torch.no_grad()
def even_net(x):
    F, o = learned_net(x)
    F, y = F.float(), ((x * 255 - color[:, None, None]).abs() < 50).all(1)
    return torch.where(y & ~pf.sees_robot(F, o.float())[:, None, None], o.float()[:, None, None], F), o

pf.trans, shown = after, {}
for name, dead, n in (("지금", 0.0, learned_net), ("작은 차이 무시 0.5", 0.5, learned_net), ("작은 차이 무시 1.0", 1.0, learned_net), ("고른 점수", 0.0, even_net)):
    pf.dead, net = dead, n
    rs = shown[name] = [fly(s, "belief") for s in hid_seeds]
    s = np.concatenate([unseen(r["visible"]) for r in rs])
    out = np.array([w[np.abs(X - q).max(1) > FOV / 2].sum() for r in rs for X, w, q in zip(r["X"], r["w"], r["drone"])])
    nll = np.concatenate([r["nll"] for r in rs])
    print(f"{name:<12} | " + " | ".join(f"{a}~{b}초 시야 밖 입자 {out[m].mean():4.0%}, NLL {nll[m].mean():5.2f}" for a, b in BINS for m in [(s > a + .01) & (s <= b + .01)] if m.any()))
pf.dead, net = 0.0, learned_net
for name, file in (("지금", "far_now"), ("작은 차이 무시 1.0", "far_dead")):
    print(name); film(shown[name][0], file)
""", "시야 밖 입자 확인")

md("""
## 다음 단계

`trans.pt`가 관측 모델과 전이 모델을 합친 필터입니다. 3단계(둘을 함께 학습, proposer 포함)는 여기서 시작합니다.
**4번의 마지막 두 줄, 5번 표, 6번 그림, 7번 표**를 보면 3단계로 갈지, 전이 모델을 고칠지 정할 수 있습니다.
""")
code("""
DOWNLOAD = False   #@param {type:"boolean"}
if DOWNLOAD and "google.colab" in sys.modules:
    from google.colab import files
    files.download(str(OUT / "trans.pt"))
print("결과 폴더:", OUT, sorted(p.name for p in OUT.iterdir()))
""", "trans.pt 내려받기 (Drive를 쓰지 않을 때)")
write("transition_model")
