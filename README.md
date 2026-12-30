<div align="center">

<p align="center">
  <img src="./docs/assets/hero-banner.svg" alt="NAS Photo Studio：面向本地 NAS 相册的多标签分类、语义检索与多用户物理隔离工作台" width="100%" />
</p>

[![Python](https://img.shields.io/badge/Python-3.10%2B-1F2328?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![FastAPI](https://img.shields.io/badge/FastAPI-2.2.0-1F2328?style=flat-square&logo=fastapi&logoColor=white)](src/api/main.py)
[![TensorRT](https://img.shields.io/badge/TensorRT-10.3%20FP16-24527A?style=flat-square&logo=nvidia&logoColor=white)](configs/models.yaml)
[![Jetson Orin](https://img.shields.io/badge/Jetson%20Orin-NVJPG%20%7C%20VIC%20%7C%20CUDA-24527A?style=flat-square&logo=nvidia&logoColor=white)](src/core/hw_accel.py)
[![LanceDB](https://img.shields.io/badge/Vector%20DB-LanceDB-4B5563?style=flat-square)](src/core/vector_store.py)
[![SQLite WAL](https://img.shields.io/badge/Storage-SQLite%20WAL-4B5563?style=flat-square&logo=sqlite&logoColor=white)](src/core/db.py)
[![Privacy](https://img.shields.io/badge/Privacy-100%25%20Local%20%26%20Isolated-24527A?style=flat-square)](src/auth/path_sandbox.py)
[![Tests](https://img.shields.io/badge/Pytest-24%20Tests-1F2328?style=flat-square&logo=pytest&logoColor=white)](tests/)

<p>
  <strong>
    <a href="#-核心亮点">核心亮点</a> ·
    <a href="#-web-工作台全景">功能全景</a> ·
    <a href="#-10-大智能分类与防误判">智能分类</a> ·
    <a href="#-系统架构">系统架构</a> ·
    <a href="#-快速开始">快速开始</a> ·
    <a href="#-rest-api-速览">API 文档</a> ·
    <a href="#-多用户与隐私隔离">多用户安全</a>
  </strong>
</p>

</div>

**NAS Photo Studio** 是一套面向家庭 / 个人 NAS 海量相册的 **高精度多标签自动分类、自然语言语义检索与本地图库管理工作台**。  
专为 **NVIDIA Jetson Orin（16GB 统一内存，JetPack 6 / L4T R36.4）** 深度优化：从底层的双核 **NVJPG / VIC / CUDA 硬件加速**，到全本地 **TensorRT FP16 多模型推理与按需 VLM 双系统**，再到 **NAS 原图只读挂载 + 每用户物理级数据隔离**，让数万张私人照片在完全离线、零隐私外传的前提下实现秒级组织与检索。

---

## ✨ 核心亮点

<p align="center">
  <img src="./docs/assets/core-pillars.svg" alt="三大核心架构支点：极速硬件加速扫描、全本地多模型热切换、强隐私物理级隔离" width="100%" />
</p>

### 1. ⚡ 极速扫描与 Jetson Orin 原生硬件加速

面向 NAS 机械盘、SMB/FUSE 网络挂载和十万级照片库，在软件流水线与硬件算子两侧同时做极致优化：

- **专用硬件加速库**（[src/native/](src/native/) + [src/core/hw_accel.py](src/core/hw_accel.py)）
  - **双核 NVJPG + VIC**：硬件加速 JPEG / RAW 内嵌预览解码、EXIF 自动旋转与尺寸缩放（`orin_nvjpg_vic.cpp`），免去数百毫秒的 RAW 全量解码。
  - **CUDA `sm_87` 预处理核**：抗锯齿多区域裁剪、缩放与归一化直接在 GPU 上完成（`orin_cuda_kernels.cu`）。
  - **多线程流水线 + 系统核心保护**：默认预留 `3` 个 CPU 核心给系统内核、SMB 挂载与 Web UI，解码工作线程（`4`）与异步 WebP 落盘线程（`2`）绑定非保留核并降低调度优先级，同时在 [start.sh](start.sh) 限制 `OMP / OPENBLAS / TOKIO / RAYON` 隐式线程池扩张——**后台高速跑图，前台交互依然丝滑**。
- **NAS 友好的零浪费增量扫描**（[src/core/scanner.py](src/core/scanner.py)）
  - **纯扩展名跳过**：`NON_IMAGE_SKIP_EXTS` 在文件名阶段直接过滤视频/音频/压缩包/代码等非图文件，对 SMB/FUSE 挂载实现 **0 次多余 `stat()` 系统调用**，并规避 `/gvfs` 慢速 `realpath()` 遍历。
  - **垃圾目录屏蔽 & 实况配对**：自动跳过 `@eaDir`、`.@__thumb`、`#recycle`、`.Trash*` 等 NAS 系统目录；自动将 Apple **Live Photo** 静图与伴生 `.MOV/.MP4` 配对管理。
  - **`BLAKE3` 内容哈希去重**：拆分路径表（`photo_files`）与内容表（`photos`），**移动目录、重命名或跨文件夹重复备份命中已有哈希时，0 次 GPU 重复推理**，自动继承历史标签与人工纠偏。
  - **掉线熔断保护**：增量扫描前校验文件骤降比例（默认 `nas_drop_abort_ratio: 0.50`），防止 NAS 断连导致数据库被误标记清空。

### 2. 🧠 全本地多模型部署与解耦热升级

无需任何云端 API Key，全部视觉、人脸、OCR 与可选大模型均在本地运行：

- **单 CUDA Context 共享低内存架构**：Jetson 统一内存下每多开一个 CUDA 进程会白耗 `300~500 MB` 上下文；本项目在逻辑上以统一 `Provider` 接口解耦模型，运行期**共享同一个推理 Worker 与单个 CUDA Context**。
- **Vision / Text Tower 分离策略**：`SigLIP 2` 启动时一次性预计算并缓存全部类别 Prompt 文本向量（`prompt_cache_*.npz`），批处理期间**自动卸载 Text Tower**，节省约 `600~800 MB` 统一内存；仅在自然语言搜图时按需唤醒。
- **模型注册表一键切换**（[configs/models.yaml](configs/models.yaml)）
  - 语义主干：默认 `siglip2_so400m_fp16`（`384×384`，`1152-D`，TRT FP16），可随时切换轻量高速版 `siglip2_base_fp16`（`224×224`，`768-D`）。
  - 辅助视觉：`scrfd_10g_fp16`（人脸检测 + 5 关键点）、`sface`（128-D 身份聚类）、`ppocr_v4_det_fp16`（文本布局检测）。
  - **快慢双系统可选 VLM**：支持通过 `llama-server`（OpenAI 协议，如 `LFM3-Omni-2B`）或 `Ollama`（如 `qwen3-vl:4b`）按需开启二次复核与未分类兜底，默认关闭且支持网页一键开关、用完即卸释放内存。
- **零 GPU 重算与影子重索引**：修改 `taxonomy.yaml` 阈值或提示词后调用 `refuse`，基于已存向量秒级重算全库标签；升级主干模型时向量按 `model_id` 在 LanceDB 分表隔离，支持**后台影子重索引与无损回滚**。

### 3. 🔒 强隐私保护与多用户物理级隔离

从文件系统到会话鉴权，每一层都围绕“私人相册绝不外泄”设计：

- **100% 本地闭环，零数据外传**：原图、缩略图、人脸特征、语义向量与逆地理编码（内置纯离线词库 `OFFLINE_GAZETTEER`，[src/core/location_cluster.py](src/core/location_cluster.py)）全部留在本地 NVMe，无任何遥测或云端推理请求。
- **NAS 原图只读挂载 (`:ro`)**：推荐以 NFS / SMB 只读模式挂载（Docker 默认 `:ro`），从操作系统层面杜绝原图被意外修改或损坏。
- **每用户物理级独立数据仓**（`data/users/<user_id>/`，[src/auth/](src/auth/)）：
  - 每位用户拥有完全独立的 **SQLite 图库**（`db/photos.db`）、**LanceDB 向量库**、**个人校准探针**、**缩略图与工作缓存**以及私有上传目录（`library/`）。
  - 全局仅共享底层只读模型推理池，在 16GB Orin 上支持多成员并发而不倍增显存。
- **严格越权防护与全介质鉴权**：
  - `PathSandbox`（[src/auth/path_sandbox.py](src/auth/path_sandbox.py)）强制限制普通用户仅可访问个人 `library/` 或管理员授权的 `allowed_roots` 白名单目录，阻断路径穿越与软链接越权。
  - `/media/thumbs/*`、`/media/work/*`、原图及人脸头像接口全部强制校验 `HttpOnly` Cookie 会话归属（`nps_session`）。
- **无外网也可用的账号安全体系**：支持 `approval`（管理员审批）/ `invite_code`（邀请码）/ `open`（开放注册）三种准入策略，修改密码自动踢出其他设备会话，并提供**三重忘记密码通道**（离线个人恢复密钥 / 管理员签发 15 分钟一次性 8 位重置码 / 可选 SMTP 邮箱验证码）。

---

## 🖥️ Web 工作台全景

内置 Apple Photos 风格的响应式 Web UI（[web/](web/)），开箱即用，无需额外 Node.js 构建：

| 模块 | 能力说明 |
| :--- | :--- |
| **全部照片** | 多标签交集/并集筛选、自然语言语义搜图、原图/Live Photo 播放、AI 判据 `evidence` 查看、人工正向锁定/负向永久剔除误标 |
| **地图足迹** | 基于离线 GPS 聚类与逆地理词库按城市/地点展示拍摄足迹，支持手动重命名、合并地点与补录位置 |
| **专项视图** | 一键切换 **实况 (Live Photo)**、**HEIC**、**RAW**、**未分类** 与 **回收站**（支持还原/彻底移除） |
| **人物相册** | 基于 `SCRFD-10G` + `SFace` 128-D 向量的自动人物聚类，支持人物头像预览、重命名与跨簇合并 |
| **重复清理** | 双阶段混合查重（`BLAKE3` 字节级完全重复 + `SigLIP 2 + 16×16 RGB + dHash` 视觉相似），提供**智能合并入回收站 / 仅从图库隐藏 / 删除磁盘重复文件**三种策略 |
| **存储源与上传** | 目录浏览器、多 NAS 文件夹独立挂载/扫描/取消、实时 SSE 进度条，以及网页端直接拖拽上传照片/Live Photo 至个人私有空间 |
| **快慢双系统开关** | 顶栏/设置内一键启停本地 VLM 辅助复核引擎，支持对指定或未分类图片按需分析 |
| **账户与安全中心** | 首次启动初始化向导、账号审批管理、设备会话查看与踢出、目录白名单授权、离线恢复密钥轮换与三重找回密码 |

---

## 🎯 10 大智能分类与防误判

系统通过 [configs/taxonomy.yaml](configs/taxonomy.yaml)（`schema_version: 2.2.0`）定义 **10 个业务多标签**，支持受控共存与自由扩展：

| # | 类别 | 核心判定逻辑 | 关键防误判措施 |
| :-: | :--- | :--- | :--- |
| 1 | **`人物`** | 非截图/纯文档前提下，通过三道门禁的真实前景人脸 ≥ 1 或高置信背影补充 | 6 组互斥对比度硬负向拦截花朵、猴子、雕像、玩偶、二次元及屏幕翻拍人像 |
| 2 | **`合照`** | 通过三道门禁的真实前景人脸 ≥ 2 且满足前景占比一致性 | 双指标（面积比 + 最小像素边长）过滤单人打卡照里的远景路人 |
| 3 | **`是否手机截图`** | 无相机 EXIF + PNG/长图比例/分辨率特征 + 顶部状态栏双切片语义分 + OCR 密度 | 精准区分**微信保存的无 EXIF 生活原图**与真正的 App 截屏 |
| 4 | **`文档`** | 纸质合同/发票/书页/证件/白板/实拍 PPT 语义分 + `PP-OCRv4` 多行文本密度 | 排除街头招牌与商品包装，避免误标 |
| 5 | **`风景`** | 山海湖林雪漠等自然风光或城市天际线、古建筑群、桥梁夜景 | 大头自拍（高人脸占比）自动抑制；全身打卡照允许与 `人物 / 旅游` 共存 |
| 6 | **`宠物`** | 猫、狗、宠物兔、仓鼠等真实家养宠物 | 显式排除毛绒玩具、卡通表情包以及猴子/猛兽等野生或动物园动物 |
| 7 | **`植物`** | 花卉微距、盆栽绿植、花束、叶片主体级 Prompt 高于背景风景 | 人像公园打卡场景抬高阈值，避免背景草木误标 |
| 8 | **`天空`** | 全图 + 上半 2/3 区域双高分命中蓝天白云、日落晚霞、星空、彩虹 | 过滤“街拍顶部露一小条灰白阴天”的假阳性 |
| 9 | **`旅游照片`** | **多常驻地自动识别 + 行程会话（Trip Session）**为主，强地标视觉特征为辅 | 自动识别居住地/老家等多常驻地；行程时间窗内无 GPS 的相机照自动继承，且隔离当天在家截屏 |
| 10 | **`美食/饮品`** | 菜肴、餐点、甜点、水果、咖啡、茶饮、酒水等饮食主体 | 配合负向提示排除空桌面、街景与菜单截图 |

### 跨类抑制矩阵（防相册污染）

| 先决高置信类别 | 默认抑制行为（均可在 `taxonomy.yaml` 调整） |
| :--- | :--- |
| **`是否手机截图`** | 默认抑制 `风景`、`天空`、`植物`、`旅游照片`；截图内人脸仅记录信号，不混入生活 `人物 / 合照` |
| **`文档`** | 默认抑制 `风景`、`天空`、`植物`；证件/书页上的印刷小头像不混入生活 `人物 / 合照` |

### 三道人脸防误判门禁漏斗

```mermaid
flowchart LR
    Img["1280px 保真工作图\n(长图双切片保护)"] --> G1["门禁 1 · SCRFD-10G\n高置信度 + 5 关键点拓扑校验\n过滤极远景路人与对称花盘"]
    G1 -->|0 人脸| Body["无正脸背影补充\n(强负向排除猴子/雕像/截图)"]
    G1 -->|候选框外扩 1.8×| G2["门禁 2 · SigLIP 2 分组对比度竞争\nHuman vs 灵长类 / 动物 /\n花卉 / 雕塑玩偶 / 屏幕印刷品"]
    G2 -->|P_human 胜出| OK["确认真实生活人物"]
    G2 -->|负向组胜出| Drop["一票否决\n记录精细拒识原因"]
    G2 -->|灰区冲突| G3["门禁 3 · 可选 VLM 懒加载\n输出结构化 JSON 最终裁决"]
    G3 --> OK
    G3 --> Drop
```

---

## 🏗️ 系统架构

### 端到端流水线概览

<p align="center">
  <img src="./docs/assets/pipeline-overview.svg" alt="端到端全本地处理流水线：从只读发现、硬件预处理、单上下文推理到门禁融合与物理隔离存储" width="100%" />
</p>

### 总体解耦架构图

```mermaid
flowchart TD
    UI["Web Photo Studio (原生 HTML/CSS/JS)\n全部照片 · 地图足迹 · 人物 · 重复清理 · 管理后台"] -->|REST API + SSE + HttpOnly Cookie| API

    subgraph Auth["认证与隔离层 (src/auth)"]
        Guard["会话鉴权 & 防爆破"]
        Sandbox["PathSandbox 目录白名单"]
        AuthDB[("data/auth/auth.db")]
    end

    subgraph Core["Core 业务与编排层 (纯 CPU，共享进程)"]
        API["FastAPI 网关 (v2.2.0)"]
        Scanner["Pass 1 增量扫描器\n零 stat 过滤 · Live 配对 · BLAKE3 去重"]
        HW["Jetson 硬件加速与线程调度\nNVJPG + VIC + CUDA · 预留 3 系统核"]
        Cluster["全局聚类引擎\n多常驻地行程 · 离线地名 · 人物聚类 · 查重"]
        Fusion["融合决策引擎\n对比度门禁 · 跨类抑制 · 纠偏锁定"]
    end

    subgraph Inference["全局共享推理池 (单 CUDA Context)"]
        Registry["ModelRegistry (local:// 或 http://)"]
        Emb["SigLIP 2 Vision (TRT FP16)\nText Tower 预计算后卸载"]
        Face["SCRFD-10G + SFace"]
        OCR["PP-OCRv4 Det"]
        VLM["可选 VLM 复核 (按需启停)\nllama-server / Ollama"]
    end

    subgraph Users["物理隔离用户数据仓 (data/users/user_id/)"]
        DB[("SQLite WAL\nphotos.db")]
        Vec[("LanceDB\n按 model_id 分表")]
        Cache[("1280px 工作图 + 384px 缩略图\n+ 个人私有 library/")]
    end

    NAS[("NAS 照片库 (SMB/NFS 只读 :ro)")] --> Scanner
    API --> Guard --> Sandbox
    Guard --> AuthDB
    API --> Scanner & Cluster & Fusion
    Scanner --> HW --> Cache
    Scanner --> Registry
    Registry --> Emb & Face & OCR
    Registry -.->|灰区 / 按需| VLM
    Emb --> Vec & DB
    Face & OCR --> DB
    Cluster & Fusion --> DB & Vec
```

> **人工纠偏永久锁定机制**：用户在前端添加标签（`state='active'`）或删除误判标签（`state='rejected'`）时，均写入 `is_user_override = 1`。此后无论修改规则执行 `refuse`，还是更换主干模型执行 `reindex`，被人工纠偏的结果都不会被覆盖“死灰复燃”，并可直接用于训练个人专属线性校准头（`scripts/train_probe.py`）。

---

## 📊 实测性能与精度基线

以下数据来自本机 **NVIDIA Jetson Orin 16GB（JetPack 6 / L4T R36.4.7 / CUDA 12.6 / TensorRT 10.3.0 / `MAXN`）** 实测基线：

| 指标 | 实测值 | 说明 |
| :--- | :--- | :--- |
| 默认语义主干 | `siglip2_so400m_fp16` | `384×384` 高清 `1152-D`（TRT FP16）；备选轻量版 `siglip2_base_fp16`（`224×224`） |
| 视觉编码吞吐量（SO400M-384） | **`9.1 张/秒`** | `110.24 ms/张`（`729 token` 高细节表征） |
| 人脸检测 + 门禁 1 延迟 | **`17.31 ms/张`** | `SCRFD-10G` TRT FP16 |
| 轻量文本布局检测延迟 | **`23.73 ms/张`** | `PP-OCRv4 Det` TRT FP16 |
| 进程峰值主机内存 (RSS) | **`2.03 GiB`** | 预计算 Prompt 后自动卸载 Text Tower |
| 运行期剩余统一内存 | **`7.24 / 15.29 GiB`** | 余量充裕，可并行运行 Web UI 或按需拉起 VLM |
| 11 类真实高危难例回归测试 | **`11 / 11 (100%)`** | 花 / 猕猴 / 猫 / 单人+路人 / 合照 / 无 GPS 行程继承 / 带人脸截图抑制 / 发票 |
| 自动化测试套件 (`pytest`) | **`24` 个测试用例** | 覆盖基础存储、硬件加速多线程、热切换、多用户隔离及前后端集成 |

---

## 🚀 快速开始

### 1. 环境准备

- 推荐硬件：**NVIDIA Jetson Orin 系列（16GB 统一内存，JetPack 6 / L4T R36.4）**
- Python 虚拟环境：项目根目录 `.venv/`（隔离系统 `numpy` / `cv2` ABI）
- （可选）将 NAS 照片共享以**只读方式**挂载至本地：

```bash
sudo mkdir -p /mnt/nas/photos

# 方式 A：NFS 只读挂载（推荐，海量小文件性能更佳）
sudo mount -t nfs -o ro,nolock,nfsvers=4 192.168.1.100:/volume1/photo /mnt/nas/photos

# 方式 B：SMB / CIFS 只读挂载
sudo mount -t cifs //192.168.1.100/photo /mnt/nas/photos \
  -o ro,username=你的NAS账号,password=你的密码,iocharset=utf8,vers=3.0
```

### 2. 一键启动（推荐）

[start.sh](start.sh) 会自动完成：环境变量与线程数保护 →（如缺失）编译 `liborin_hw_accel.so` 硬件加速库 →（首次）拉取模型权重 → 构建 TensorRT FP16 引擎并预缓存提示词向量 → 启动 Web 服务：

```bash
# 环境自检（可选）
.venv/bin/python scripts/check_env.py

# 一键启动（默认端口 8090，避开常见占用 8080 的 llama-server）
./start.sh

# 自定义端口启动
PORT=9000 ./start.sh

# 优雅停止服务（确保 SQLite WAL 正常落盘）
./stop.sh
```

启动后在浏览器访问：
- **Web 工作台**：`http://127.0.0.1:8090`（首次访问自动进入管理员初始化向导）
- **Swagger 交互文档**：`http://127.0.0.1:8090/docs`

### 3. Docker Compose 部署

[docker/docker-compose.yml](docker/docker-compose.yml) 默认以只读（`:ro`）挂载 `NAS_PHOTOS_DIR`，容器映射端口为 `8080:8080`：

```bash
cd docker
NAS_PHOTOS_DIR=/mnt/nas/photos docker compose up -d --build
# 访问 http://127.0.0.1:8080
```

### 4. CLI 命令行工具

无需打开浏览器即可完成扫描、多标签筛选、语义搜图、规则重算与模型升级（[scripts/classify_cli.py](scripts/classify_cli.py)）：

```bash
# 增量扫描目录（断点续跑 + BLAKE3 去重 0 GPU 重算）
.venv/bin/python scripts/classify_cli.py scan "/mnt/nas/photos"

# 多标签筛选（all = 交集，any = 并集）
.venv/bin/python scripts/classify_cli.py list --tags "旅游照片,合照" --match all
.venv/bin/python scripts/classify_cli.py list --tags "宠物,植物" --match any

# 自然语言语义搜图
.venv/bin/python scripts/classify_cli.py search "blue sky over mountain lake"

# 修改 configs/taxonomy.yaml 后零 GPU 秒级重算全库标签
.venv/bin/python scripts/classify_cli.py refuse

# 在线切换并影子重索引为其他视觉主干模型
.venv/bin/python scripts/classify_cli.py reindex siglip2_base_fp16 --activate
```

---

## 📁 目录结构

```text
.
├── README.md                              # 项目首页与完整文档
├── PLAN.md                                # 分阶段实施计划
├── pyproject.toml                         # 项目元信息与 pytest 配置
├── start.sh / stop.sh                     # 一键启动（默认 8090）/ 优雅停止脚本
├── docs/assets/                           # README 首页矢量视觉资产 (SVG)
├── configs/
│   ├── models.yaml                        # 模型注册表、硬件加速参数与多用户认证配置
│   └── taxonomy.yaml                      # 10 大类别 Prompt、门禁阈值、跨类抑制与行程规则
├── src/
│   ├── api/                               # FastAPI 路由入口与稳定业务 DTO
│   │   ├── main.py                        # 核心 API / Studio / 媒体鉴权 / 静态资源服务
│   │   ├── schemas.py                     # 图库、检索、扫描业务 schema
│   │   └── auth_schemas.py                # 登录注册、找回密码、用户管理 schema
│   ├── auth/                              # 多用户认证与物理级隔离引擎
│   │   ├── auth_db.py                     # 用户、会话、邀请码、重置工单数据库
│   │   ├── security.py                    # 密码哈希、恢复密钥与会话令牌管理
│   │   ├── path_sandbox.py                # 目录白名单沙箱与越权拦截
│   │   └── workspace.py                   # 每用户独立 SQLite / LanceDB / 缓存空间调度
│   ├── core/                              # 核心业务逻辑
│   │   ├── hw_accel.py                    # NVJPG/VIC/CUDA ctypes 封装与系统核保护调度器
│   │   ├── scanner.py                     # NAS 增量扫描、Live Photo 配对、BLAKE3 去重、掉线熔断
│   │   ├── exif_rules.py                  # EXIF 提取、HEIC/RAW 元数据解析与截图启发式规则
│   │   ├── thumbnails.py                  # 1280px 工作图 + 384px 缩略图 + 长图双切片
│   │   ├── trip_cluster.py                # 多常驻地推断与旅游行程会话切分
│   │   ├── location_cluster.py            # 纯离线 GPS 逆地理编码词库与地点聚类
│   │   ├── person_cluster.py              # SFace 128-D 人脸特征提取与人物聚类
│   │   ├── duplicates.py                  # 两阶段混合重复检测与 3 策略合并清理
│   │   ├── fusion.py                      # 三道门禁、跨类抑制与 10 分类融合引擎
│   │   ├── calibration.py                 # 个人纠偏 Linear Probe 线性校准头
│   │   ├── db.py                          # SQLite WAL 持久化数据层
│   │   ├── vector_store.py                # LanceDB 向量存储（按 model_id 隔离）
│   │   └── config.py                      # 配置加载与路径解析
│   ├── native/                            # Jetson Orin 原生硬件加速源代码
│   │   ├── orin_nvjpg_vic.cpp             # 双核 NVJPG + VIC 硬件解码与缩放
│   │   ├── orin_cuda_kernels.cu           # sm_87 CUDA 多区域裁剪、缩放与归一化
│   │   └── liborin_hw_accel.so            # 预编译动态链接库
│   ├── providers/                         # 可插拔模型 Provider（共享单 CUDA Context）
│   │   ├── base.py / registry.py          # 抽象接口与热切换注册表
│   │   ├── siglip_provider.py             # SigLIP 2 (TRT FP16 + Text Tower 按需卸载)
│   │   ├── scrfd_provider.py              # SCRFD-10G 人脸检测 + 5 关键点
│   │   ├── ocr_det_provider.py            # PP-OCRv4 文本布局检测
│   │   ├── trt_runner.py                  # TensorRT 10.3 FP16 推理运行时
│   │   └── vlm_provider.py                # 可选 VLM 复核（OpenAI / Ollama 双协议）
│   └── worker/pipeline.py                 # Pass 1 / Pass 2 异步流水线与影子重索引
├── web/                                   # Apple 风格原生前端工作台（免构建）
│   ├── index.html / css/style.css
│   ├── assets/                            # 应用图标与 Web Manifest
│   └── js/                                # app.js / auth_ui.js / photo_map.js / icons.js
├── scripts/                               # 运维、编译、下载、评测与训练脚本
│   ├── build_hw_accel.sh                  # 编译 Jetson NVJPG/VIC/CUDA 原生加速库
│   ├── check_env.py / download_models.py / export_trt.py
│   ├── classify_cli.py / benchmark.py / eval_hard_cases.py / train_probe.py
├── tests/                                 # 24 个自动化测试 + 11 类难例测试集
└── docker/                                # JetPack 6 容器镜像与 Compose 编排
```

> **数据目录 `data/`（已被 `.gitignore` 严格忽略，永不进入版本库）**：运行时自动存放模型权重（`data/models/`）、账户库（`data/auth/auth.db`）、各用户物理隔离数据仓（`data/users/<user_id>/`）与离线地图瓦片缓存（`data/map_tiles/`）。

---

## 🔌 REST API 速览

默认基地址：`http://127.0.0.1:8090`（完整请求/响应 Schema 见在线 `/docs` 与 `/redoc`）。

<details>
<summary><b>展开查看全部核心 API 路由分组</b></summary>

### 1. 基础图库、检索与运维

| 方法 | 路径 | 说明 |
| :---: | :--- | :--- |
| `GET` | `/api/v1/health` | 服务健康状态、统一内存水位与运行时模型状态 |
| `GET` | `/api/v1/categories` | 获取全部业务分类与计数 |
| `GET` | `/api/v1/photos` | 分页与多标签交集/并集筛选（`tags` / `match`） |
| `GET` | `/api/v1/photos/{photo_id}` | 照片详情、EXIF/GPS、路径及标签判据 `evidence` |
| `GET` | `/api/v1/photos/{photo_id}/{thumbnail\|preview\|original\|live}` | 鉴权读取缩略图 / 1280px 预览图 / 原图 / Live 视频 |
| `PATCH` | `/api/v1/photos/{photo_id}/tags` | 人工添加锁定（`active`）或永久剔除误标（`rejected`） |
| `GET` | `/api/v1/search` | 自然语言语义搜图（`q` / `top_k`） |
| `POST` | `/api/v1/jobs/scan` / `GET /api/v1/jobs/{job_id}` | 提交增量扫描任务并查询进度 |
| `POST` | `/api/v1/admin/refuse` | 零 GPU 秒级重算全库融合标签 |
| `POST` | `/api/v1/admin/reindex` | 后台影子重索引并支持自动切换新模型 |

### 2. Web Studio 增强接口

| 方法 | 路径 | 说明 |
| :---: | :--- | :--- |
| `GET` | `/api/v1/studio/bootstrap` / `/api/v1/studio/photos` | 工作台初始化聚合数据与增强筛选列表 |
| `GET` | `/api/v1/studio/fs/browse` | 沙箱保护下的目录浏览器 |
| `POST` | `/api/v1/studio/upload` | 批量上传照片/Live Photo 至用户私有目录 |
| `GET/POST/DELETE` | `/api/v1/studio/folders` | 挂载源管理、触发扫描、取消任务（`/jobs/cancel`） |
| `GET/POST` | `/api/v1/studio/persons` | 人物聚类列表、重命名（`/rename`）与合并（`/merge`） |
| `GET/POST` | `/api/v1/studio/locations` / `/map/points` | 地点聚类、地图足迹点位、离线瓦片缓存与补录位置 |
| `GET/POST` | `/api/v1/studio/duplicates` | 双阶段查重、3 策略合并清理与恢复忽略项 |
| `GET/POST` | `/api/v1/studio/vlm/{status\|toggle\|analyze}` | 快慢双系统 VLM 状态、一键启停与按需分析 |
| `GET` | `/api/v1/studio/events` | 实时任务进度 SSE 推送流 |

### 3. 多用户认证与管理

| 方法 | 路径 | 说明 |
| :---: | :--- | :--- |
| `GET` | `/api/v1/auth/status` | 查询初始化状态、当前用户与注册/上传/SMTP 策略 |
| `POST` | `/api/v1/auth/setup` | 首次启动创建超级管理员并无损接管历史单用户图库 |
| `POST` | `/api/v1/auth/register` / `login` / `logout` | 账号申请、登录（`HttpOnly` Cookie）与退出 |
| `POST` | `/api/v1/auth/password/change` | 改密并自动踢出其他设备历史会话 |
| `GET/DELETE` | `/api/v1/auth/sessions` | 查看与强制下线活跃登录设备 |
| `POST` | `/api/v1/auth/recovery-key/rotate` | 轮换离线恢复密钥 |
| `POST` | `/api/v1/auth/forgot/{recovery-key\|request-admin\|send-email-otp\|confirm-code}` | 三重找回密码通道 |
| `GET/POST/PATCH/DELETE` | `/api/v1/admin/users` | 管理员审批、停用、配置目录白名单与删除用户 |
| `GET/PUT` | `/api/v1/admin/auth-settings` | 切换准入模式（审批/邀请码/开放）、上传与 SMTP 配置 |
| `POST/DELETE` | `/api/v1/admin/invites` | 生成与吊销邀请码 |
| `GET/POST` | `/api/v1/admin/reset-requests` | 审批/拒绝密码重置工单并签发一次性 8 位重置码 |

</details>

---

## 🛠️ 常见调优与开发指南

<details>
<summary><b>1. 调整分类松紧度与常驻地（0.1 秒生效）</b></summary>

编辑 [configs/taxonomy.yaml](configs/taxonomy.yaml)：
- 调整各分类 `min_sigmoid_prob` / `min_logit_margin` 或补充 `positive_prompts` / `negative_prompts`。
- 如需手动补充常驻地坐标（避免回老家或历史居住地被标为 `旅游照片`）：
  ```yaml
  travel_rules:
    manual_home_locations:
      - { name: "居住地", lat: 31.2304, lon: 121.4737, radius_km: 50.0 }
  ```
- 保存后运行 `.venv/bin/python scripts/classify_cli.py refuse` 秒级重算全库标签。

</details>

<details>
<summary><b>2. 开启可选 VLM 快慢双系统复核</b></summary>

在 [configs/models.yaml](configs/models.yaml) 中配置 `providers.ollama_vlm_verifier`：
- 支持 `api_style: "openai"`（兼容本机 `llama-server`，如 `LFM3-Omni-2B`）或 `api_style: "ollama"`（如 `qwen3-vl:4b`）。
- 支持 `assist_mode: "manual_only"`（默认，网页手动勾选按需调用）或 `"untagged_and_borderline"`。
- 也可直接在 Web 工作台顶栏/设置内一键开关；关闭后自动释放统一内存。

</details>

<details>
<summary><b>3. 训练个人专属校准头与回归评测</b></summary>

```bash
# 当人工纠偏正负样本积累充足（每类各 >= 4 张）时，2 秒训练个人校准头：
.venv/bin/python scripts/train_probe.py
.venv/bin/python scripts/classify_cli.py refuse

# 重新编译 Jetson Orin 硬件加速库
bash scripts/build_hw_accel.sh

# 吞吐量与统一内存压测
.venv/bin/python scripts/benchmark.py

# 11 类高危难例端到端验收
.venv/bin/python scripts/eval_hard_cases.py

# 完整单元测试与集成测试（24 项）
.venv/bin/python -m pytest -v
```

</details>

---

## 🔐 多用户与隐私隔离

系统默认开启多用户认证（`auth.enabled: true`）：

1. **首次启动初始化**：打开网页自动创建首个管理员账号，生成一次性展示的 **离线恢复密钥（`NASP-XXXX-XXXX-XXXX-XXXX`）**；若检测到历史单用户图库 `data/db/photos.db`，自动无损迁移至管理员空间。
2. **数据完全物理隔离**：不同用户的照片、标签、人物命名、地点足迹、重复清理、语义向量与搜索结果均存放在各自 `data/users/<user_id>/` 目录中，互不可见。
3. **管理员审批 & 沙箱授权**：普通用户默认只能读写自己的 `library/` 私有上传空间；管理员可在「系统设置 → 用户管理」按需授权指定 NAS 只读目录白名单（`allowed_roots`）。
4. **离线密码找回**：凭离线恢复密钥即可无网自助重置密码（并自动轮换密钥）；遗失密钥可提交重置工单由管理员签发 **15 分钟有效的一次性 8 位重置码**；也可按需启用 SMTP 邮箱验证码。
