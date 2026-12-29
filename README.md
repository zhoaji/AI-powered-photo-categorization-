# Local NAS Photo Classification System — Architecture Guide

面向 **NAS 海量照片本地自动分类** 的高精度、可扩展、模型解耦架构文档。  
当前目标运行环境：**NVIDIA Jetson Orin 系列（16GB 统一内存，JetPack 6 / L4T R36.4.7）**。

---

## 1. 项目目标与分类范围

### 1.1 目标分类（多标签，受控共存与抑制）

系统输出以下 10 个业务类别（支持多标签共存，同时通过**跨类抑制矩阵**防止逻辑污染，例如防止“风景截图”污染“风景/旅游相册”，可在 `configs/taxonomy.yaml` 中自由扩展更多自定义类别）：

1. `人物`（单人/多人真实前景人物）
2. `合照`（≥ 2 名有效真实前景人物，排除远景路人与屏幕/海报人像）
3. `是否手机截图`（手机/平板屏幕截图、长截图、App 界面截屏）
4. `文档`（纸质文件、合同、发票、书页、证件、白板、现场拍摄的 PPT，以及翻拍报纸剪报/书页上的印刷老照片与带图注页面）
5. `风景`（自然风光、城市天际线、港口船舶、户外建筑环境）
6. `宠物`（猫、狗、兔子、仓鼠等真实家养宠物，排除野生/动物园动物与玩偶）
7. `植物`（以花卉、绿植、盆栽、树木叶片特写为**拍摄主体**）
8. `天空`（以蓝天白云、日落晚霞、星空、彩虹为**显著视觉主体**）
9. `旅游照片`（离开常驻地的行程照片或具备强旅行地标特征的照片）
10. `美食/饮品`（菜肴、餐点、甜点、水果、咖啡、茶饮、酒水等饮食主体照片）

### 1.2 核心质量要求

- **高精确率，严控典型误判**：
  - 禁止将**花朵、玩偶、雕塑、插画、车轮**误判为“人脸/人物”。
  - 禁止将**猴子、猩猩等灵长类**误判为“人物”，同时也禁止将其误判为家养“宠物”。
  - 禁止将**手机截图中的头像/网图人像**或**海报/电视屏幕人像**混入真实生活“人物/合照”。
  - 禁止将**微信/社交软件保存的无 EXIF 照片**与**真实手机截图**混判。
  - 禁止将**单人打卡照 + 远景小路人**误判为“合照”。
  - 禁止将**搬家/探亲等第二常驻地日常照**或**出差当天在家的截图**误染为“旅游照片”。
- **前后端与模型完全解耦**：前端只消费标准化业务标签与检索结果；更换底层模型或新增分类时前端零改动，支持新老模型**后台影子重索引与 A/B 对比**。
- **完全本地化与原图零侵入**：NAS 目录只读挂载，所有数据不出局域网，适配 Jetson 16GB 统一内存约束。

---

## 2. 当前设备基线与 Jetson 专属资源优化

### 2.1 硬件/软件实测基线

| 维度 | 实测规格 |
| :--- | :--- |
| CPU | 8 核 ARM Cortex-A78AE (`aarch64`, 最高 1.984 GHz) |
| GPU / 加速栈 | `Orin (nvgpu)`，CUDA `12.6` + cuDNN `9.3.0` + TensorRT `10.3.0` |
| 电源模式 | `MAXN` |
| 内存（CPU/GPU 共享） | 总计 `15 GiB`，当前可用 `7.5 GiB`（另有 `7.6 GiB` zram swap） |
| 存储 | NVMe `468 GiB`，可用 `162 GiB` |
| 运行时 | Python `3.10.12`、`docker` 已安装 |

> [!WARNING]
> **实测发现的 3 个 Jetson 环境关键约束**
> 1. **NumPy ABI 冲突**：系统 Python 存在 `numpy 2.2.6` 与系统 `cv2`（基于 NumPy 1.x 编译）冲突，必须使用独立虚拟环境或 JetPack 6 容器隔离。
> 2. **ARM64 GPU 轮子源**：标准 PyPI 上的 `torch` / `onnxruntime-gpu` 在 `aarch64` 下通常无 Tegra GPU 支持，必须使用 JetPack 6 (`cu126`) 官方源或直接基于系统已有的 `tensorrt 10.3.0` 运行引擎。
> 3. **多进程 CUDA Context 开销**：在 Jetson 统一内存架构下，**每多开一个独立 CUDA 进程会额外消耗 300~500 MB 固定上下文内存**。因此模型层必须在逻辑上解耦（独立 Provider 接口），但在本机部署时**共享同一个推理 Worker 进程与单个 CUDA Context**（同时保留切换为远程 `http://` 推理节点的能力）。

### 2.2 统一内存预算（视觉/文本编码器拆分优化，常驻 ≤ 3.5 GB）

`SigLIP 2 SO400M` 包含图像编码器与多语言文本编码器两部分。批量扫描照片时分类 Prompt 是固定的，因此采用**“启动时预计算全部 Prompt 文本向量并落盘缓存，批处理期间卸载 Text Tower、仅常驻 Vision Tower”**的策略，可额外节省 `~600~800 MB` 统一内存：

| 组件 | 推荐规格 | 预计内存/显存占用 | 加载策略 |
| :--- | :--- | :--- | :--- |
| 语义图像主干 | `SigLIP 2 SO400M-patch14-384` **Vision Tower** (TRT FP16) | `~0.85 GB` | 推理 Worker 常驻（空闲可卸载） |
| 语义文本编码器 | `SigLIP 2 SO400M` **Text Tower** (ONNX/TRT) | `~0.75 GB` | **启动预计算 Prompt 后卸载**；仅实时语义搜图时按需唤醒 |
| 轻量备选主干 | `SigLIP 2 Base-patch16-224` Vision Tower (TRT FP16) | `~0.30 GB` | 配置一键切换 |
| 人脸检测 + 关键点 | `SCRFD-10G` (TRT / ONNX CUDA FP16, `640x640`) | `~0.15 GB` | 与主干共享同一 CUDA Context |
| 轻量文本检测 | `PP-OCRv5 mobile_det` (仅 Det) | `~0.10 GB` | 与主干共享同一 CUDA Context |
| Core API + 数据库 | FastAPI + SQLite(WAL) + LanceDB | `~0.40 GB` | 常驻（纯 CPU 进程，不占 CUDA Context） |
| 疑难复核 VLM（可选） | `Qwen3-VL-2B` / `SmolVLM2-2.2B` (4-bit) | `~1.8 ~ 2.5 GB` | **仅灰区队列非空且批扫描暂停时按需拉起，完事即卸载** |

---

## 3. 总体解耦架构

采用 **「Core 业务编排层 + 统一协议推理层（本地单 Context / 远程 HTTP 可切换） + 文件与内容双层版本化存储」** 设计：

```mermaid
flowchart TD
    UI["前端 Web UI / NAS 相册客户端"] -->|REST API 业务标签/查询| API

    subgraph Core["Core 业务与编排进程 (纯 CPU, 无 CUDA 开销)"]
        API["REST API 网关"]
        Scanner["两阶段扫描器\nPass 1: 文件去重 + EXIF/GPS全局行程聚类\nPass 2: 视觉推理调度"]
        Pre["多尺度预处理层\n(HEIC/RAW快速提图 + 1280px保比例工作图缓存)"]
        Fusion["融合决策引擎 (Fusion Engine)\n对比度门禁 + 跨类抑制矩阵 + 可选线性校准头"]
    end

    subgraph Inference["Inference 推理进程 (本机单 CUDA Context 或 远程 GPU 节点)"]
        Router["Provider Router (local:// 或 http://)"]
        Emb["EmbeddingProvider\n(SigLIP 2 Vision FP16 + 预缓存Prompt向量)"]
        Face["FaceProvider\n(SCRFD-10G + 5关键点几何门禁)"]
        Text["TextDetProvider\n(PP-OCRv5 mobile_det)"]
        VLM["VerifierProvider (灰区懒加载)\n(Qwen3-VL-2B 4-bit)"]
    end

    subgraph Storage["数据与缓存存储层 (本地 NVMe)"]
        DB[("SQLite WAL\nphoto_files / photos / trips\nphoto_signals / photo_tags / review_queue")]
        Vec[("LanceDB\nembeddings_{model_id}")]
        Cache[("NVMe 工作图缓存\n1280px WebP + 长图切片策略")]
    end

    NAS[("NAS 照片库 (SMB/NFS 只读挂载 :ro)\n过滤 @eaDir / #recycle / LivePhoto伴生视频")] --> Scanner
    API --> DB
    API --> Scanner
    Scanner --> Pre
    Pre --> Cache
    Pre --> DB
    Scanner --> Router
    Router --> Emb & Face & Text
    Emb --> Vec & DB
    Face --> DB
    Text --> DB
    Fusion --> DB & Vec
    Fusion -->|仅 1%~3% 灰区冲突框| VLM
    VLM --> DB
```

### 3.1 关键工程补充设计

1. **文件内容与文件路径分离（解决 NAS 移动/重命名/重复备份痛点）**
   - NAS 用户经常整理重命名目录（如把 `未整理` 改为 `2025新疆`），或在不同备份目录存有重复照片。
   - 拆分为 `photo_files`（路径级）与 `photos`（内容 `blake3` 哈希级）：**重命名、移动文件夹或跨目录重复照片命中已有哈希时，0 次 GPU 重复推理**，历史标签与人工纠偏结果自动继承。
   - **NAS 掉线保护**：增量扫描前校验挂载点哨兵与文件骤降比例；若 SMB/NFS 意外断连导致目录为空，立即中止扫描并告警，**严禁误清空或误标记数据库**。
2. **多尺度保真工作图缓存（修复小缩略图导致合照漏检与长截图失真问题）**
   - **为什么不能只生成 `384px` 缩略图？**
     - 10 人合照若缩到 `384px`，单张人脸仅 `12px`，`SCRFD` 会漏检且裁剪后无法分辨人猴/花朵；
     - `1080×6000` 的手机长截图若按长边缩到 `384px`，宽度仅剩 `69px`，文字与 UI 完全糊成色块。
   - **正确做法**：
     - 针对 `HEIC/HEIF`（`pillow-heif` 转 sRGB）与相机 `RAW`（直接提取内嵌预览 JPEG，耗时 `< 10ms`，避免 `500ms+` 全量解码），在本地 NVMe 生成 **长边 `1280px`（WebP 质量 82，单张约 `80~140 KB`）** 的工作缓存图。
     - **超长图保护**：当 `max(w,h) / min(w,h) > 2.2`（典型长截图/长文档）时，限制**短边 ≥ `720px`**，并在送入 `SigLIP 2` 时抽取「顶部窗口（含手机状态栏）+ 中部窗口」双切片特征取最大响应，彻底解决长截图拉伸变形失真。
     - 10 万张照片的工作图缓存仅占约 `10~14 GB` NVMe（当前剩余 `162 GB` 充裕），也可配置为“推理完仅保留 `384px` 前端展示缩略图、自动清理 `1280px` 临时工作图”。
3. **两阶段全局扫描（解决旅游常驻地冷启动问题）**
   - **Pass 1（纯 I/O + EXIF 秒级扫描）**：过滤群晖 `@eaDir`、威联通 `.@__thumb`、`#recycle` 及 Live Photo 伴生短视频，快速提取全库拍摄时间与 GPS（剔除 `(0,0)` 非法坐标），先完成全局**多常驻地识别**与**旅游行程会话（Trip Session）切分**。
   - **Pass 2（GPU 批处理视觉推理）**：按批次执行视觉编码、人脸检测、裁剪对抗复核与多标签融合。

---

## 4. 高精度核心设计：三道门禁防误判机制（升级版）

针对 **“花被认成人脸”、“猴子被认成人”、“玩具/雕塑/屏幕海报被认成人”**，建立三级交叉校验漏斗：

```mermaid
flowchart LR
    Img["1280px 保真工作图"] --> G1["门禁 1: SCRFD-10G (640/960)\n高置信度 + 5关键点拓扑校验"]
    G1 -->|0 人脸| BodyFallback["无正脸分支:\n高阈值背影/侧脸校验\n(强负向排除猴子/雕像/截图)"]
    G1 -->|疑似人脸框| Crop["基于 1280px 图外扩 1.8x 裁剪"]
    Crop --> G2["门禁 2: SigLIP 2 分组对比度竞争\nSoftmax(Human vs 花卉/灵长类/宠物/雕像玩偶/屏幕印刷品)"]
    G2 -->|P_human 胜出且绝对分达标| ValidFace["确认为真实生活人物"]
    G2 -->|负向组胜出| Reject["一票否决\n记录精细原因如 primate / flower / screen_2d"]
    G2 -->|熵高/灰区冲突| G3["门禁 3: 灰区 VLM 懒加载复核\n输出严格 JSON 判决"]
    G3 --> ValidFace
    G3 --> Reject
```

### 4.1 门禁 1：检测器置信度与 5 关键点几何拓扑校验
- 主人脸检测阈值 `≥ 0.72`；多人场景下同图次要人脸允许下探至 `0.60`（用于召回合照边缘人物，但**必须**通过门禁 2）。
- 几何与关键点约束：
  - 基于 `1280px` 工作图，人脸框短边 `≥ 28px`（等价原图约 `80px+`），过滤极远景蚂蚁路人。
  - 宽高比 `0.60 ≤ w / h ≤ 1.45`。
  - 5 关键点拓扑：双眼位于鼻尖上方、嘴角位于鼻尖下方、两眼水平间距占框宽 `18% ~ 68%`、鼻尖到两眼连线偏移不过度畸变（直接淘汰大部分对称圆花盘与车轮）。

### 4.2 门禁 2：裁剪区域分组对比度竞争（Group Contrastive Verification）
> **改进点说明**：`SigLIP 2` 原始余弦相似度区间较窄且不同 Prompt 存在先验偏置，直接用原始分数相减不够稳健。因此对全图多标签采用 **校准 Sigmoid 概率**，而对“单个裁剪框究竟是不是真人”这一**互斥分类问题**，采用 **带温度系数的分组 Logit Softmax 竞争 + 最低绝对人类 Logit 双重门限**。

将候选框在 `1280px` 工作图上外扩 `1.8x`（保留耳朵、毛发、肩膀、花瓣或相框边缘上下文），计算以下 **6 个互斥语义组** 的组内最大 Logit `L_g`，再做组间 Softmax `P_g = softmax(L_g / τ)`：
1. **`G_human`（真实人类）**：`a real life photograph of a human face`, `a real person's head and shoulders`
2. **`G_primate`（灵长类动物）**：`a monkey, macaque, ape, gorilla, chimpanzee, baboon, orangutan`
3. **`G_animal`（宠物与其他动物）**：`a cat, dog, pet face, wild animal`
4. **`G_flora`（花卉与植物）**：`a flower, sunflower, daisy, blossom, petals, plant, Pareidolia object`
5. **`G_artificial`（雕塑/玩偶/假人）**：`a statue, sculpture, stone carving, doll, plush toy, action figure, mannequin, robot`
6. **`G_2d_media`（二次元/屏幕翻拍/印刷品）**：`an anime character, cartoon, illustration, painting, poster, ID photo on paper, face displayed on a phone screen or TV`

**判决规则**：
- **确认真人**：`L_human ≥ T_abs_human` 且 `P_human ≥ 0.70` 且 `L_human - max(L_non_human) ≥ M_accept`
- **明确否决**：`max(L_non_human) > L_human` 或 `P_human ≤ 0.30` → 一票否决，并记录胜出的负向组（如 `rejected:G_primate`、`rejected:G_flora`、`rejected:G_2d_media`）
- **灰区待审**：其余边界样本写入 `review_queue`，交由门禁 3 VLM 复核。

### 4.3 无正脸人物补充与门禁 3（灰区 VLM 复核）
- **无正脸补充（唯美背影/大侧脸）**：当 `SCRFD` 未检出正脸时，仅在非截图、非文档前提下，要求全图 `G_human_body_back_view` 同时大幅领先于 `G_primate`、`G_artificial` 与纯风景分，才允许打上 `人物`（且无正脸分支默认不单独触发 `合照`，除非后续接入人体框检测或 VLM 确认）。
- **门禁 3（VLM 懒加载）**：仅针对占全量 `1%~3%` 的灰区样本，在主扫描队列空闲时拉起 4-bit 轻量 VLM 给出最终 JSON 裁决，完毕立即卸载释放统一内存。

---

## 5. 九大类别判定矩阵与跨类抑制规则

### 5.1 跨类优先级与抑制矩阵（防止相册污染）

| 先决高置信类别 | 默认抑制行为（均可在 `taxonomy.yaml` 开关） | 设计原因 |
| :--- | :--- | :--- |
| **`是否手机截图 = True`** | 默认抑制 `风景`、`天空`、`植物`、`旅游照片`；若截图内检出人脸（如聊天视频/公众号配图/小红书截图），标记在 `signals` 中但**默认不归入生活 `人物`/`合照`** | 避免打开“人物/风景/旅游”相册全是网图截屏与聊天截图 |
| **`文档 = True`** | 默认抑制 `风景`、`天空`、`植物`；纸质证件/书页上的印刷小头像（命中 `G_2d_media` 或占比较小）**不归入生活 `人物`/`合照`** | 避免身份证复印件、宣传单、带插图的教材污染人物相册 |

### 5.2 各类别精细判定逻辑

| 类别 | 主判定信号 | 防误判与边界优化细节 |
| :--- | :--- | :--- |
| **1. 是否手机截图** | ① 无相机 `Make/Model` 与曝光三要素 EXIF；<br>② PNG 格式、路径/文件名含 `Screenshot/截屏/screen`、或像素精确匹配主流手机/平板分辨率及超长图比例 (`h/w > 2.2`)；<br>③ 顶部切片 + 全图 `SigLIP 2` UI/状态栏语义分 | **区分微信保存的生活原图**：微信压缩图也无 EXIF 且常为 JPG，必须靠 **UI 语义分 + `PP-OCR det` 规整排版密度** 区分；无 UI 且像自然实拍的归入正常照片而非截图 |
| **2. 文档** | 先排除纯手机 App 截图；`SigLIP 2` 命中纸质文档/合同/发票收据/书页/手写笔记/证件/白板/现场实拍投影 PPT + `PP-OCR det` 文本行密度达标 | **过滤街头招牌与商品包装**：要求文本行具备多行段落分布或纸张/屏幕边界语义，避免街拍路牌误判为文档 |
| **3. 人物** | 非截图/非纯文档前提下：通过三道门禁的**真实生活人脸 ≥ 1** 且最大人脸面积占比 `≥ 0.5%`；或高置信无正脸真人背影补充 | `G_flora` / `G_primate` / `G_artificial` / `G_2d_media` 四组硬负向拦截花、猴、雕像、海报与屏幕人像 |
| **4. 合照** | 通过三道门禁的**真实生活人脸 ≥ 2**，且满足前景一致性约束 | **双指标过滤背景路人**：① 第二大人脸面积 `≥` 最大人脸面积的 `22%~25%`（3人以上团建大合照则要求前 3 张人脸面积中位数达标且无单张超大特写垄断）；② 次要人脸框短边像素达标 |
| **5. 宠物** | `SigLIP 2` 命中家养真实宠物（猫、狗、宠物兔、仓鼠、龙猫、宠物鹦鹉等） | **双重负向排除**：既排除毛绒玩具/卡通表情包，也**显式排除动物园/野生动物（猴子、鹿、大象、猛禽等）**与餐桌食物 |
| **6. 植物** | `SigLIP 2` **特写/主体级 Prompt**（花卉微距、盆栽绿植、花束、植物叶片主体）高于背景级风景 Prompt | 叠加主体约束：若存在大面积前景人物（`max_face_area > 1.5%`，如公园人像打卡），提高植物触发阈值，避免草木背景误标（赏花人像多标签共存需花海/花束强显著度） |
| **7. 天空** | 全图 + **上半 2/3 裁剪区** `SigLIP 2` 均高分命中蓝天白云、日落晚霞、火烧云、星空银河、彩虹 | 过滤“街拍顶部露出一小条灰白阴天”的假阳性；要求无大面积室内/文档特征且人脸占比受控 |
| **8. 风景** | `SigLIP 2` 命中自然风光（山海湖林雪漠）或城市风光（天际线、古建筑群、大桥夜景） | 若单人大头自拍占满画面（如 `max_face_area > 8%`），自动抑制风景标签；中小比例人物全身打卡照允许 `旅游 + 人物/合照 + 风景` 多标签共存 |
| **9. 旅游照片** | **多常驻地时空聚类 + 行程会话（Trip Session）为主，强视觉特征为辅**：<br>① **多常驻地识别**：按空间网格（~15km）统计照片出现的**独立月份数/周数**，自动把家庭住址、父母家、长期办公地或历史居住城市均识别为**常驻地（Resident Locations）**（支持配置文件手动指定补充）；<br>② **行程切分**：连续离开所有常驻地 `> 60 km` 的照片序列聚合成一次 `Trip [start_time, end_time]`；处于该时间窗内、有相机 EXIF 且非截图/非文档的无 GPS 照片自动继承旅游标签；<br>③ NAS 父文件夹名辅助提示（可选开关，如目录名含 `旅行/旅游/三亚/日本` 等）；<br>④ 完全无 GPS 且无行程上下文时，仅高阈值命中机舱舷窗、登机牌/火车票、著名景区地标时打标 | 彻底解决“搬家换城市后全变旅游照”、“回老家过周末变旅游照”以及“出差当天上午在家截屏被传染成旅游照”三大痛点 |

---

## 6. 建议的标准化目录结构

```text
photo analysis/
├── README.md                    # 本架构文档
├── PLAN.md                      # 分阶段详细实施计划与验收标准
├── configs/
│   ├── models.yaml              # 模型注册表（模型ID、local/http模式、尺寸、批大小、卸载超时）
│   └── taxonomy.yaml            # 9大类别 Prompt 组、6组防误判硬负向词、跨类抑制矩阵、常驻地配置
├── src/
│   ├── core/
│   │   ├── config.py            # 配置加载与热重载校验
│   │   ├── db.py                # SQLite WAL 数据层（文件与内容哈希分离、版本化信号）
│   │   ├── vector_store.py      # LanceDB 向量存储抽象（按 model_id 隔离）
│   │   ├── scanner.py           # NAS 安全挂载校验、@eaDir过滤、blake3哈希去重
│   │   ├── trip_cluster.py      # Pass 1: 多常驻地推断与旅游行程会话（Trip Session）切分
│   │   ├── exif_rules.py        # EXIF 提取、截图特征判定、HEIC/RAW 元数据解析
│   │   ├── thumbnails.py        # 1280px 保真工作图 + 超长截图双窗口切片生成
│   │   ├── fusion.py            # 对比度门禁、跨类抑制矩阵与 9 分类融合决策引擎
│   │   └── calibration.py       # 可选：基于冻结向量的轻量 Linear Probe 个人数据校准头
│   ├── providers/               # 标准化模型抽象接口与实现（共享单 CUDA Context 或远程调用）
│   │   ├── base.py              # ABC: EmbeddingProvider / FaceProvider / TextDetProvider / VerifierProvider
│   │   ├── siglip_provider.py   # SigLIP 2 (Vision TRT FP16 + 启动预缓存文本向量)
│   │   ├── scrfd_provider.py    # SCRFD-10G 人脸与 5 关键点几何门禁
│   │   ├── ocr_det_provider.py  # PP-OCRv5 mobile_det 文本行布局检测
│   │   └── vlm_provider.py      # 灰区 VLM 复核（按需懒加载 / 空闲自动卸载）
│   ├── worker/
│   │   └── pipeline.py          # Pass 1 & Pass 2 异步批处理、断点续跑、影子重索引队列
│   └── api/
│       ├── main.py              # FastAPI 入口
│       └── schemas.py           # 面向前端的稳定业务 DTO（零模型细节暴露）
├── scripts/
│   ├── check_env.py             # Jetson CUDA 12.6 / TRT 10.3 / HEIC / OpenCV 环境自检
│   ├── export_trt.py            # ONNX 导出与 TensorRT 10.3 FP16 Engine 构建
│   ├── benchmark.py             # 吞吐量与 Jetson 统一内存水位压测
│   ├── eval_hard_cases.py       # 难例与人工纠偏黄金集（Golden Set）回归评测
│   └── train_probe.py           # 可选：利用人工纠偏样本在冻结向量上秒级训练校准分类头
├── tests/
│   └── fixtures/                # 本地难例测试集（花/猴/雕像/长截图/微信图/合照等，不提交敏感图）
└── docker/
    └── docker-compose.yml       # 容器化部署编排（NAS 只读挂载 :ro）
```

---

## 7. 数据库核心表设计（去重、版本隔离与纠偏闭环）

```sql
-- 1. 唯一图像内容表（以 blake3 内容哈希为主键：移动/重命名/重复文件零重复推理）
CREATE TABLE photos (
    photo_id      TEXT PRIMARY KEY,          -- blake3 content hash
    width         INTEGER,
    height        INTEGER,
    aspect_ratio  REAL,
    mime_type     TEXT,
    taken_at      TEXT,
    gps_lat       REAL,                      -- 已清洗剔除 (0,0) 非法坐标
    gps_lon       REAL,
    has_camera_exif INTEGER DEFAULT 0,       -- 是否包含真实相机 Make/Model/曝光参数
    exif_json     TEXT,
    trip_id       TEXT,                      -- 关联推断出的旅游行程会话 ID（可为空）
    work_img_path TEXT,                      -- 1280px NVMe 工作缓存路径
    thumb_path    TEXT,                      -- 前端展示缩略图路径
    status        TEXT DEFAULT 'pending',    -- pending / indexed / error
    updated_at    TEXT
);

-- 2. NAS 文件路径映射表（支持同一张照片在 NAS 多个备份目录共存、移动检测与掉线软删除保护）
CREATE TABLE photo_files (
    file_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path     TEXT NOT NULL UNIQUE,
    photo_id      TEXT NOT NULL REFERENCES photos(photo_id),
    file_size     INTEGER,
    mtime         REAL,
    folder_hint   TEXT,                      -- 父目录名特征
    is_missing    INTEGER DEFAULT 0,         -- 软标记缺失，防止挂载波动丢数据
    last_seen_at  TEXT
);

-- 3. 旅游行程会话表（由 Pass 1 全局时空聚类生成）
CREATE TABLE trips (
    trip_id       TEXT PRIMARY KEY,
    start_at      TEXT NOT NULL,
    end_at        TEXT NOT NULL,
    center_lat    REAL,
    center_lon    REAL,
    dist_from_home_km REAL,
    photo_count   INTEGER
);

-- 4. 模型原始信号表（按 model_id 严格隔离，支持新老模型共存与秒级重跑 Fusion）
CREATE TABLE photo_signals (
    photo_id      TEXT NOT NULL,
    signal_type   TEXT NOT NULL,             -- face_gate1 / face_crop_gate2 / text_det / siglip_global / vlm_gate3
    model_id      TEXT NOT NULL,             -- e.g. scrfd_10g_fp16, siglip2_so400m_fp16
    payload_json  TEXT NOT NULL,             -- 框、关键点、6组对比度Logit、拒识原因等
    created_at    TEXT,
    PRIMARY KEY (photo_id, signal_type, model_id)
);

-- 5. 最终业务标签表（前端唯一消费源 + 人工纠偏黄金样本沉淀）
CREATE TABLE photo_tags (
    photo_id         TEXT NOT NULL,
    tag              TEXT NOT NULL,          -- 9大业务类别枚举（若为人工显式移除则 state='rejected'）
    state            TEXT DEFAULT 'active',  -- active (命中) / rejected (人工显式排除某误判标签!)
    confidence       REAL NOT NULL,
    source           TEXT NOT NULL,          -- rule / fusion / probe / vlm / user
    schema_version   TEXT NOT NULL,          -- taxonomy 配置版本
    is_user_override INTEGER DEFAULT 0,      -- 1 = 人工锁定（正向添加或显式剔除均不再被重算覆盖）
    evidence_json    TEXT,                   -- 可解释依据（供调试与前端展示）
    updated_at       TEXT,
    PRIMARY KEY (photo_id, tag)
);

-- 6. 灰区 VLM 复核队列
CREATE TABLE review_queue (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id      TEXT NOT NULL,
    reason        TEXT NOT NULL,             -- e.g. face_crop_ambiguous
    crop_bbox     TEXT,
    status        TEXT DEFAULT 'queued',     -- queued / processing / done / failed
    result_json   TEXT,
    created_at    TEXT
);
```

> [!TIP]
> **人工纠偏的正向与负向锁定 (`state = 'active' | 'rejected'`)**：在早期版本中，用户如果把一张“误判为人物的花”删掉 `人物` 标签，若直接物理删除该行，下次重算规则时又会被重新打上 `人物`！加入 `state = 'rejected'` + `is_user_override = 1` 后，**人工删掉的误判标签会被永久记住，且可直接导出作为负样本回归测试集和线性校准头的训练数据**。

---

## 8. 标准化 REST API 接口详细规范（前端对接手册）

后端服务默认监听 `http://0.0.0.0:8080`，启动后可直接访问内置交互式接口文档：
- **Swagger UI**：`http://<设备IP>:8080/docs`
- **ReDoc**：`http://<设备IP>:8080/redoc`
- **OpenAPI JSON**：`http://<设备IP>:8080/openapi.json`

前端与后端完全通过以下业务 DTO 通信，**所有照片列表/详情返回结构均不绑定任何底层具体模型字段**，未来更换底层模型时前端无需改动一行代码。

### 8.1 接口总览

| 模块 | 方法 | 路径 | 用途说明 |
| :--- | :--- | :--- | :--- |
| 系统与分类 | `GET` | `/api/v1/health` | 服务状态、分类统计计数、统一内存水位、当前运行时模型状态 |
| 系统与分类 | `GET` | `/api/v1/categories` | 获取全部可用业务分类列表及各分类当前有效照片数量 |
| 照片浏览 | `GET` | `/api/v1/photos` | 分页查询照片，支持单标签/多标签交集 (`all`) 或并集 (`any`) 筛选 |
| 照片浏览 | `GET` | `/api/v1/photos/{photo_id}` | 获取单张照片完整详情（EXIF/GPS/行程 ID、NAS 路径、标签判据 `evidence`、人工剔除记录） |
| 照片浏览 | `GET` | `/api/v1/photos/{photo_id}/thumbnail` | 获取 `384px` WebP 缩略图二进制流 (`image/webp`) |
| 人工纠偏 | `PATCH` | `/api/v1/photos/{photo_id}/tags` | 人工添加正向锁定标签 (`active`) 或永久剔除误判标签 (`rejected`) |
| 语义搜图 | `GET` | `/api/v1/search` | 自然语言描述搜图（按余弦相似度排序返回） |
| 扫描与任务 | `POST` | `/api/v1/jobs/scan` | 提交 NAS 目录两阶段增量/全量扫描分类任务（支持异步后台执行） |
| 扫描与任务 | `GET` | `/api/v1/jobs/{job_id}` | 查询异步扫描或影子重索引任务实时进度与汇总结果 |
| 运维与模型 | `POST` | `/api/v1/admin/refuse` | 修改 `taxonomy.yaml` 规则/阈值后，**零 GPU 消耗**秒级重算全库标签 |
| 运维与模型 | `POST` | `/api/v1/admin/reindex` | 为新模型执行后台影子重索引，完成后可自动切换为当前生效模型 |

---

### 8.2 各接口请求参数与响应示例

#### 1) 健康检查与运行概览 — `GET /api/v1/health`

```bash
curl http://127.0.0.1:8080/api/v1/health
```

**响应示例 (`200 OK`)**：
```json
{
  "status": "ok",
  "schema_version": "1.2.0",
  "unified_memory": {
    "MemTotal": 15.29,
    "MemAvailable": 6.87
  },
  "tag_counts": {
    "人物": 4,
    "旅游照片": 3,
    "植物": 3,
    "合照": 2,
    "天空": 1,
    "宠物": 1,
    "文档": 1,
    "是否手机截图": 1,
    "风景": 1
  },
  "models_runtime": {
    "active_models": {
      "embedding": "siglip2_base_fp16",
      "face": "scrfd_10g_fp16",
      "text_det": "ppocr_v4_det_fp16",
      "verifier": "ollama_vlm_verifier"
    },
    "loaded_embedding_models": { "siglip2_base_fp16": "tensorrt_fp16" },
    "loaded_face_models": { "scrfd_10g_fp16": "tensorrt_fp16" },
    "loaded_text_models": { "ppocr_v4_det_fp16": "tensorrt_fp16" }
  }
}
```

#### 2) 获取分类枚举与统计计数 — `GET /api/v1/categories`

供前端侧边栏/顶栏动态渲染分类导航与角标数字（未来在 `taxonomy.yaml` 新增第 10 个分类后前端自动展示）：

```bash
curl http://127.0.0.1:8080/api/v1/categories
```

**响应示例 (`200 OK`)**：
```json
{
  "categories": [
    "是否手机截图", "文档", "人物", "合照", "风景", "宠物", "植物", "天空", "旅游照片"
  ],
  "counts": {
    "人物": 4,
    "旅游照片": 3,
    "植物": 3
  }
}
```

#### 3) 分页查询与多标签筛选照片 — `GET /api/v1/photos`

| Query 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `tags` | `string` | `null` | 逗号分隔的类别名称，如 `旅游照片,合照`；不传则返回全库有效照片 |
| `match` | `string` | `"all"` | `all` = 同时命中所有指定标签（交集）；`any` = 命中任一标签（并集） |
| `page` | `int` | `1` | 页码（从 `1` 开始） |
| `page_size` | `int` | `50` | 每页条数（`1 ~ 200`） |

```bash
# 查询同时属于“旅游照片”且属于“合照”的照片
curl -G "http://127.0.0.1:8080/api/v1/photos" \
  --data-urlencode "tags=旅游照片,合照" \
  --data-urlencode "match=all" \
  --data-urlencode "page=1" \
  --data-urlencode "page_size=20"
```

**响应示例 (`200 OK`)**：
```json
{
  "total": 1,
  "page": 1,
  "page_size": 20,
  "items": [
    {
      "photo_id": "9f82c1d0...",
      "width": 1200,
      "height": 800,
      "taken_at": "2026-05-02T11:00:00",
      "gps_lat": null,
      "gps_lon": null,
      "trip_id": "trip_77fc3f0638",
      "file_paths": [
        "/mnt/nas/photos/2026_Sanya/09_sanya_trip_day2_nogps_group.jpg"
      ],
      "tags": [
        { "tag": "旅游照片", "confidence": 0.95, "source": "trip_cluster", "is_user_override": 0 },
        { "tag": "合照", "confidence": 0.78, "source": "fusion", "is_user_override": 0 },
        { "tag": "人物", "confidence": 0.7628, "source": "siglip_gate2", "is_user_override": 0 }
      ],
      "thumbnail_url": "/api/v1/photos/9f82c1d0.../thumbnail"
    }
  ]
}
```

#### 4) 获取照片详情与 AI 判据 (`evidence`) — `GET /api/v1/photos/{photo_id}`

```bash
curl http://127.0.0.1:8080/api/v1/photos/9f82c1d0...
```

**响应示例 (`200 OK`)**：
```json
{
  "photo_id": "9f82c1d0...",
  "width": 1200,
  "height": 800,
  "mime_type": "image/jpeg",
  "taken_at": "2026-05-02T11:00:00",
  "gps_lat": null,
  "gps_lon": null,
  "has_camera_exif": true,
  "trip_id": "trip_77fc3f0638",
  "status": "indexed",
  "files": [
    {
      "file_path": "/mnt/nas/photos/2026_Sanya/09_sanya_trip_day2_nogps_group.jpg",
      "folder_hint": "2026_Sanya",
      "filename": "09_sanya_trip_day2_nogps_group.jpg",
      "is_missing": 0
    }
  ],
  "tags": [
    {
      "tag": "合照",
      "state": "active",
      "confidence": 0.78,
      "source": "fusion",
      "schema_version": "1.2.0",
      "is_user_override": 0,
      "updated_at": "2026-12-22T10:19:05+00:00",
      "evidence": {
        "foreground_group_people": 2,
        "total_verified_faces": 2,
        "second_to_first_area_ratio": 0.812
      }
    }
  ],
  "rejected_overrides": [],
  "thumbnail_url": "/api/v1/photos/9f82c1d0.../thumbnail"
}
```

#### 5) 获取缩略图流 — `GET /api/v1/photos/{photo_id}/thumbnail`

前端 `<img src="/api/v1/photos/{photo_id}/thumbnail" />` 直接引用，返回 `Content-Type: image/webp`（长边 `384px`，读取本地 NVMe 缓存，不唤醒 NAS 机械硬盘）。若不存在返回 `404`。

#### 6) 人工纠偏打标与误标永久剔除 — `PATCH /api/v1/photos/{photo_id}/tags`

- `state = "active"`：人工补充/锁定该标签，`is_user_override` 置为 `1`。
- `state = "rejected"`：人工剔除模型误判标签，`is_user_override` 置为 `1`。**后续无论调用 `refuse` 重算规则还是 `reindex` 更换底层模型，被剔除的误标都不会再“死灰复燃”。**

```bash
curl -X PATCH "http://127.0.0.1:8080/api/v1/photos/9f82c1d0.../tags" \
  -H "Content-Type: application/json" \
  -d '{
    "updates": [
      { "tag": "旅游照片", "state": "active", "note": "人工确认三亚行程" },
      { "tag": "植物", "state": "rejected", "note": "背景树叶非主体，永久排除" }
    ]
  }'
```

**响应示例 (`200 OK`)**：返回更新后的 `active_tags` 与 `rejected_overrides` 列表。

#### 7) 自然语言语义搜图 — `GET /api/v1/search`

| Query 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `q` | `string` | 必填 | 自然语言搜索词（支持英文或中文描述，如 `"sunset over mountain lake"` / `"a tabby cat"`） |
| `top_k` | `int` | `20` | 返回最相似的前 K 张照片（`1 ~ 100`） |

```bash
curl -G "http://127.0.0.1:8080/api/v1/search" \
  --data-urlencode "q=a tabby cat" \
  --data-urlencode "top_k=10"
```

**响应示例 (`200 OK`)**：
```json
{
  "query": "a tabby cat",
  "count": 1,
  "results": [
    {
      "photo_id": "4b91e0...",
      "similarity": 0.12,
      "file_paths": ["/mnt/nas/photos/04_pet_tabby_cat.jpg"],
      "tags": ["宠物"],
      "thumbnail_url": "/api/v1/photos/4b91e0.../thumbnail"
    }
  ]
}
```

#### 8) 提交 NAS 目录扫描任务与查询进度 — `POST /api/v1/jobs/scan` & `GET /api/v1/jobs/{job_id}`

```bash
# 提交后台异步扫描任务（生产推荐 run_async: true）
curl -X POST "http://127.0.0.1:8080/api/v1/jobs/scan" \
  -H "Content-Type: application/json" \
  -d '{
    "target_path": "/mnt/nas/photos",
    "run_async": true
  }'
# 返回: {"job_id": "scan_a1b2c3d4e5", "status": "running"}

# 前端轮询任务进度
curl "http://127.0.0.1:8080/api/v1/jobs/scan_a1b2c3d4e5"
```

**任务状态响应示例 (`200 OK`)**：
```json
{
  "job_id": "scan_a1b2c3d4e5",
  "job_type": "scan",
  "target_path": "/mnt/nas/photos",
  "model_id": null,
  "status": "completed",
  "total_items": 120,
  "processed_items": 120,
  "detail": {
    "elapsed_sec": 38.4,
    "pass1_scan": {
      "discovered": 1500,
      "unchanged_skipped": 1350,
      "dedup_reused_0_gpu": 30,
      "newly_queued": 120,
      "decode_errors": 0,
      "missing_reconcile": { "status": "ok", "marked_missing": 0 }
    },
    "pass1_trips": { "homes_detected": 2, "trips_detected": 4, "trip_photos_assigned": 310 },
    "pass2_gpu_processed": 120
  }
}
```

#### 9) 规则秒级重算与模型无感升级 — `POST /api/v1/admin/refuse` & `POST /api/v1/admin/reindex`

```bash
# 1. 修改 configs/taxonomy.yaml 后，零图片读取、零视觉 GPU 推理，秒级重算全库融合标签：
curl -X POST "http://127.0.0.1:8080/api/v1/admin/refuse"

# 2. 后台将视觉特征模型影子重索引为更大规格的 siglip2_so400m_fp16，完成后自动切换生效：
curl -X POST "http://127.0.0.1:8080/api/v1/admin/reindex" \
  -H "Content-Type: application/json" \
  -d '{
    "target_embedding_model_id": "siglip2_so400m_fp16",
    "activate_on_complete": true,
    "run_async": true
  }'
```

---

## 9. 部署与日常运维操作手册

### 9.1 第一步：挂载 NAS 照片目录（强烈建议只读 `:ro`）

在 Jetson 本机将群晖 / 威联通 / TrueNAS 的照片共享挂载为**只读模式**，从根源上保证原图零修改：

```bash
sudo mkdir -p /mnt/nas/photos

# 方式 A：NFS 只读挂载（推荐，海量小文件遍历性能更好）
sudo mount -t nfs -o ro,nolock,nfsvers=4 192.168.1.100:/volume1/photo /mnt/nas/photos

# 方式 B：SMB / CIFS 只读挂载
sudo mount -t cifs //192.168.1.100/photo /mnt/nas/photos \
  -o ro,username=你的NAS账号,password=你的密码,iocharset=utf8,vers=3.0
```

> [!NOTE]
> - 扫描器已默认自动跳过 `@eaDir`、`.@__thumb`、`#recycle`、`.Trash*`、`.DS_Store` 等 NAS 系统缩略图与回收站目录。
> - **挂载掉线熔断**：若 NAS 重启或网络断开导致目录文件数骤降 `> 50%`（由 `models.yaml` 中 `nas_drop_abort_ratio: 0.50` 控制），系统会自动拒绝标记缺失文件，绝不会误清空已分类数据。

---

### 9.2 第二步：启动后端服务

#### 方式一：本地隔离虚拟环境直接运行（开发与本机常驻推荐）

所有命令在工程根目录 `/home/nvidia/Desktop/photo analysis` 下执行：

```bash
# 1. 运行硬件、CUDA 12.6、TensorRT 10.3 FP16 与 HEIC/RAW 解码自检
.venv/bin/python scripts/check_env.py

# 2. （首次运行已完成）预编译全部 TensorRT 10.3 FP16 引擎并预缓存提示词向量
.venv/bin/python scripts/export_trt.py

# 3. 启动 FastAPI 服务（默认监听 8080 端口；注意保持单 worker 共享单 CUDA Context 省内存）
.venv/bin/python -m uvicorn src.api.main:app --host 0.0.0.0 --port 8080 --workers 1
```

#### 方式二：Docker Compose 容器化运行

```bash
cd docker
NAS_PHOTOS_DIR=/mnt/nas/photos docker compose up -d --build
```

---

### 9.3 CLI 命令行工具完整用法 (`scripts/classify_cli.py`)

无需启动 Web 前端或手写 `curl`，即可在终端完成全部日常操作：

```bash
# 1. 扫描并分类指定目录（支持断点续跑；未变动文件毫秒跳过；跨目录移动/改名文件按 blake3 哈希自动去重 0 次 GPU 重算）
.venv/bin/python scripts/classify_cli.py scan "/mnt/nas/photos"

# 2. 按多标签筛选结果（--match all 表示交集，--match any 表示并集）
.venv/bin/python scripts/classify_cli.py list --tags "旅游照片,合照" --match all
.venv/bin/python scripts/classify_cli.py list --tags "宠物,植物" --match any

# 3. 自然语言语义搜图
.venv/bin/python scripts/classify_cli.py search "blue sky over mountain lake"

# 4. 修改 configs/taxonomy.yaml 后秒级重新融合全库标签（0 GPU 视觉推理）
.venv/bin/python scripts/classify_cli.py refuse

# 5. 在线切换升级新视觉模型并重索引
.venv/bin/python scripts/classify_cli.py reindex siglip2_so400m_fp16 --activate
```

---

### 9.4 常见调优与扩展操作说明

#### 操作 1：调整某个类别的松紧度或防误判词（0.1 秒生效）
1. 打开 [configs/taxonomy.yaml](file:///home/nvidia/Desktop/photo%20analysis/configs/taxonomy.yaml)：
   - 若某类**漏标偏多**（Recall 偏低）：适当调低该类的 `min_sigmoid_prob` 或 `min_logit_margin`，或往 `positive_prompts` 补充一条贴切的描述句。
   - 若某类**误标偏多**（Precision 偏低）：调高 `min_logit_margin`，或把被误判的物体写进该类的 `negative_prompts`（若是误判为人脸，写进 `face_gates.gate2_contrastive.groups` 对应负向组）。
   - 若**希望手机截图也保留风景/人物标签**：修改 `suppression_rules.when_screenshot.suppress_tags` 列表即可。
2. 执行 `.venv/bin/python scripts/classify_cli.py refuse`（或调用 `POST /api/v1/admin/refuse`），系统仅重新计算文本 Prompt 向量并与已存图像向量做矩阵乘，**几万张照片秒级重算完毕，无需重跑图片 GPU 推理**。

#### 操作 2：手动指定“常驻地”以提升旅游照片精度
系统默认会自动把跨 `≥ 2 个不同月份` 或 `≥ 5 个不同日期` 出现过的城市网格全部识别为常驻地（如现居住地 + 老家）。若照片大都缺失早期数据，可在 [configs/taxonomy.yaml](file:///home/nvidia/Desktop/photo%20analysis/configs/taxonomy.yaml) 中显式补充常驻坐标：
```yaml
travel_rules:
  manual_home_locations:
    - { name: "居住地", lat: 31.2304, lon: 121.4737, radius_km: 50.0 }
    - { name: "老家",   lat: 32.0603, lon: 118.7969, radius_km: 45.0 }
```
保存后执行一次 `refuse` 即可立即重新切分全库行程。

#### 操作 3：无痛升级为更大参数量主干模型 (`SigLIP 2 SO400M-384`)
当前默认启用极速低内存版 `siglip2_base_fp16`（吞吐 `61.7 张/秒`）。若希望切换至更高分辨率、更大参数量的 `siglip2_so400m_fp16`：
```bash
# 1. 下载 SO400M ONNX 权重与校准参数
.venv/bin/python scripts/download_models.py --models siglip2_so400m_fp16

# 2. 基于本地 NVMe 1280px 缓存图执行影子重索引（免读 NAS 机械盘，且自动复用已有的人脸与 OCR 检测框！）
.venv/bin/python scripts/classify_cli.py reindex siglip2_so400m_fp16 --activate

# 3. 如需永久默认生效，将 configs/models.yaml 中 active_models.embedding 改为 "siglip2_so400m_fp16"
# （由于向量按 model_id 分表隔离存储，随时改回 "siglip2_base_fp16" + refuse 即可秒级无损回滚）
```

#### 操作 4：按需开启 VLM 二阶段辅助复核 / 未分类兜底（支持 Ollama 与 `llama-server`）
系统已内置 [src/providers/vlm_provider.py](file:///home/nvidia/Desktop/photo%20analysis/src/providers/vlm_provider.py)，同时支持 `api_style: "ollama"` 与 `api_style: "openai"`（兼容本机 `llama-server`）。开启后可对**灰区人脸裁剪框（门禁 3）**以及**未命中分类/低置信度边界照片（9 类别结构化 JSON 兜底）**进行二次复核，自动剥离 `<think>` 思考块并遵守跨类抑制与防误判硬门禁：
1. 拉取本地视觉大模型（例如 `ollama pull qwen3-vl:4b` 或启动 `llama-server` 挂载本机 `~/.cache/llama.cpp/` 中的 `Qwen3-VL-2B-Instruct-Q4_K_M.gguf`）。
2. 在 [configs/models.yaml](file:///home/nvidia/Desktop/photo%20analysis/configs/models.yaml) 中修改 `providers.ollama_vlm_verifier`：
   - `enabled: true`
   - `assist_mode: "untagged_and_borderline"`（可选 `"off"` | `"untagged_and_borderline"` | `"all"`）
   - 若接 `llama-server`，设 `api_style: "openai"` 及 `endpoint: "http://127.0.0.1:8080"`。
3. Ollama 模式下默认 `keep_alive: "0s"`，批处理结束会**立即自动从统一内存中卸载 VLM**，平时常驻内存为 0。

#### 操作 5：利用人工纠偏数据 2 秒训练个人专属线性校准头
当你通过 `PATCH /api/v1/photos/{id}/tags` 积累了一批人工添加（`active`）或人工剔除（`rejected`）标签后（每个需校准类别正负样本各 ≥ 4 张），可直接运行：
```bash
.venv/bin/python scripts/train_probe.py
.venv/bin/python scripts/classify_cli.py refuse
```
系统会在冻结的图像向量上训练轻量 `LogisticRegression` 校准头（耗时 `< 2 秒`），让分类边界进一步贴合你的个人相册分布。

#### 操作 6：性能压测、难例回归评测与单元测试
```bash
# 运行 Jetson Orin 吞吐量与统一内存水位基准测试
.venv/bin/python scripts/benchmark.py

# 运行 11 类高危难例（花/猕猴/猫/单人+路人/合照/旅游无GPS继承/带人脸截图/纸质发票）端到端验收
.venv/bin/python scripts/eval_hard_cases.py

# 运行全套自动化单元与热切换测试
.venv/bin/python -m pytest -v
```

---

## 10. 本机（Jetson Orin 16GB）实测性能与精度基线

- **当前默认激活模型组合（共享单 CUDA Context）**：
  - 语义主干：**`siglip2_so400m_fp16`**（400M Vision，`384×384`，`1152-D`，`tensorrt_fp16`；保留轻量高速备选 `siglip2_base_fp16`）
  - 人脸检测 + 关键点：`scrfd_10g_fp16` (`tensorrt_fp16`)
  - 人物身份聚类：`sface_2021dec` (128-D ONNX)
  - 轻量文本布局检测：`ppocr_v4_det_fp16` (`tensorrt_fp16`)
- **视觉编码吞吐量（SO400M-384 FP16）**：**`9.1 张/秒`** (`110.24 ms/张`，含 `384×384` 高清 `729 token` 细节表征)
- **人脸检测 + 门禁 1 延迟**：**`17.31 ms/张`**
- **轻量文本布局检测延迟**：**`23.73 ms/张`**
- **进程峰值主机内存 (RSS)**：**`2.03 GiB`**（启动预编译 Prompt 后自动卸载 1.35 GiB Text Tower）
- **运行期剩余可用统一内存**：**`7.24 GiB / 15.29 GiB`**（余量充裕，可并行拉起本地 Web 工作台或按需开启 VLM 复核）
- **11 类真实难例防误判回归测试**：**`11 / 11 (100.0%)` 全通过**（花/猕猴/猫/单人+路人/合照/旅游无GPS继承/带人脸截图抑制/纸质发票）
- **自动化单元与前后端集成测试**：**`21 / 21` 全通过**（覆盖多用户认证、账号申请审批、改密踢会话、三重密码找回、路径沙箱、跨用户数据/媒体/语义向量物理隔离、重复清理、地图足迹及双系统 VLM 协同）

---

## 11. 多用户管理、登录找回与物理级数据隔离说明

系统内置完整的多用户认证与数据隔离引擎（由 [configs/models.yaml](file:///home/nvidia/Desktop/photo%20analysis/configs/models.yaml) 中的 `auth.enabled: true` 控制，默认开启）。

### 11.1 每用户独立数据仓 + 共享 GPU 推理池架构

- **物理级数据独立（`data/users/<user_id>/`）**：
  - 每位用户拥有完全独立的 SQLite 图库（`db/photos.db`）、独立的 LanceDB 语义向量库（`db/lancedb/`）、独立的个人偏好在线自学习探针（`probe/linear_probe_*.joblib`）、独立的缩略图/人脸头像与 1280px 预览图缓存（`thumbs/`、`cache_work/`）以及个人私有相册目录（`library/`）。
  - 不同用户之间的照片、挂载源、标签修改、人物命名、地图足迹、重复清理、语义搜索与 SSE 进度流 **100% 物理隔离**；所有 `/media/thumbs/*`、`/media/work/*` 及原图接口均强制校验 `HttpOnly` 会话归属。
- **全局共享零显存膨胀**：
  - 所有用户共享底层同一个 `ModelRegistry`（`SigLIP2-SO400M`、`SCRFD-10G`、`PP-OCRv4`、`SFace` 与按需 `VLM`）及全局公平 GPU 推理锁，在 16GB Jetson Orin 上多用户并发使用时不会重复占用显存。
- **路径沙箱（`PathSandbox`）与网页直接上传**：
  - 普通用户默认仅能访问和挂载自己的 `library/` 私有空间（支持在左侧栏「存储源 → 上传」直接拖拽上传电脑/手机照片及 Live Photo 实况短片），除非管理员在后台为其授权了指定的 NAS 目录白名单（`allowed_roots`），从根源阻断跨目录浏览或软链接越权。

### 11.2 账号初始化、申请账号、修改密码与三重忘记密码流程

1. **首次启动初始化管理员**：
   - 首次打开网页时自动进入「初始化系统管理员」向导；创建首个管理员账号后，若 `data/db/photos.db` 中已有历史单用户图库数据，系统会自动无损迁移至该管理员的独立空间（无需重新扫描），并生成**专属离线恢复密钥（`NASP-XXXX-XXXX-XXXX-XXXX`）**。
2. **申请账号（三种准入模式可切换）**：
   - 登录页点击「申请账号」提交申请；默认采用 **管理员审批制 (`approval`)**（管理员在「系统设置 → 用户管理」看到红点提示后可一键批准并配置目录权限），后台亦可随时切换为 **邀请码免审开通 (`invite_code`)** 或 **开放注册 (`open`)**。
3. **修改密码与设备会话管控**：
   - 点击左下角个人账户胶囊打开「个人账户与安全中心」，输入原密码与新密码即可修改密码，并**自动强制下线其他设备上的历史会话**；同时支持查看/踢出活跃登录设备及轮换恢复密钥。
4. **忘记密码（适配本地离线与联网环境的三重找回）**：
   - **通道 1 · 离线个人恢复密钥重置**：无需外网或邮件服务器，凭 `用户名 + 恢复密钥` 秒级自助重置密码，并自动轮换新恢复密钥防重放。
   - **通道 2 · 向管理员申请一次性重置码**：遗失恢复密钥时可在登录页提交重置申请，管理员在「用户管理」点击批准后签发 **15 分钟有效的 8 位一次性重置码**，用户凭该重置码自行设置新密码（管理员全程不知晓用户新密码）。
   - **通道 3 · 可选 SMTP 邮箱验证码**：管理员在「用户管理」启用 SMTP 后，已绑定邮箱的用户可自助发送 6 位邮箱验证码（10 分钟有效）完成重置。

### 11.3 新增认证与用户管理核心 API 速览

| 接口路径 | 方法 | 权限 | 说明 |
| :--- | :---: | :---: | :--- |
| `/api/v1/auth/status` | `GET` | 公开 | 查询初始化状态、当前登录用户、注册模式与上传/SMTP 开关 |
| `/api/v1/auth/setup` | `POST` | 首次启动 | 创建首个超级管理员并自动无损接管历史单用户图库 |
| `/api/v1/auth/register` | `POST` | 公开 | 提交账号申请（按策略进入待审批或凭邀请码/开放模式直接激活） |
| `/api/v1/auth/login` / `/api/v1/auth/logout` | `POST` | 公开/登录 | 登录（下发 `HttpOnly` Cookie 与 Token，含防爆破冷却）与退出 |
| `/api/v1/auth/password/change` | `POST` | 登录用户 | 验证旧密码并修改新密码，自动吊销其他设备会话 |
| `/api/v1/auth/recovery-key/rotate` | `POST` | 登录用户 | 验证当前密码后重新生成新的离线恢复密钥 |
| `/api/v1/auth/forgot/recovery-key` | `POST` | 公开 | 忘记密码通道 1：凭个人恢复密钥离线自助重置密码 |
| `/api/v1/auth/forgot/request-admin` | `POST` | 公开 | 忘记密码通道 2（申请）：向管理员提交密码重置工单 |
| `/api/v1/auth/forgot/send-email-otp` | `POST` | 公开 | 忘记密码通道 3（选配）：向绑定邮箱发送 6 位重置验证码 |
| `/api/v1/auth/forgot/confirm-code` | `POST` | 公开 | 核销管理员签发的 8 位重置码或 6 位邮箱验证码并设新密码 |
| `/api/v1/studio/upload` | `POST` | 登录用户 | 批量上传照片/实况短片至当前用户独立私有图库目录 |
| `/api/v1/admin/users` | `GET`/`POST` | 管理员 | 查看全部用户独立图库统计与待审批列表 / 直接创建新用户 |
| `/api/v1/admin/users/{user_id}` | `PATCH`/`DELETE` | 管理员 | 审批开通、停用/启用、配置 `allowed_roots` 目录白名单、删除用户 |
| `/api/v1/admin/reset-requests/{id}/approve` | `POST` | 管理员 | 批准密码重置工单并签发 15 分钟有效的一次性 8 位重置码 |
| `/api/v1/admin/auth-settings` | `GET`/`PUT` | 管理员 | 查询与切换注册准入模式、网页上传开关及 SMTP 配置 |
