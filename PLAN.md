# 详细实施计划（PLAN — 审校增强版）

本文档为 [README.md](file:///home/nvidia/Desktop/photo%20analysis/README.md) 架构的**分阶段落地计划**。  
本次修订重点补齐了 **NAS 真实文件生态（HEIC/RAW/重复文件/目录移动/@eaDir过滤）**、**合照小人脸与超长截图分辨率失真修复**、**跨类别污染抑制（截图/文档人像不进生活人物相册）**、**多常驻地旅游行程切分** 以及 **Jetson Orin 单 CUDA Context 与文本编码器卸载省内存设计**。

在获得你确认前，不执行环境修改与业务代码编写。

---

## 总体工程策略

1. **精度先行（先过难例关，再写业务壳）**：优先用包含“花、猴、野生动物、雕塑、屏幕/海报人像、微信无 EXIF 图、超长截图、发票文档、带路人合照”的难例集跑通推理与融合门禁，指标达标后再封装完整 API 与队列。
2. **Jetson 16GB 统一内存精打细算**：
   - 逻辑上各模型通过 `Provider` 接口彻底解耦；物理上本机推理共享**单个 Worker 进程与单个 CUDA Context**（省下多进程 ~1GB 上下文损耗）。
   - `SigLIP 2` 启动时预计算全部分类/对抗 Prompt 向量并卸载 Text Tower，批处理期常驻内存压至 **3.0~3.5 GB 以内**。
3. **NAS 原图绝对安全**：全程只读访问（`:ro`），具备挂载点掉线熔断保护；路径与内容哈希解耦，移动/重命名文件夹零重复推理。

---

## Phase 0：Jetson 环境隔离、ARM64 加速验证与解码基线（预计 0.5 天）

### 详细设计过程
1. **建立隔离环境（规避系统 `numpy 2.2.6` vs `cv2` 崩溃问题）**：
   - 建立独立虚拟环境（透传系统 `tensorrt 10.3.0` 并固定兼容的 `numpy<2` + OpenCV）或使用 JetPack 6 (`L4T R36.4 / CUDA 12.6`) 容器镜像。
   - **Jetson 专属源对齐**：若使用 PyTorch / ONNX Runtime GPU，显式从 Jetson AI Lab `jp6/cu126` 索引安装 `aarch64` GPU 轮子，杜绝误装 PyPI 纯 CPU 版本；显式设置 `CUDA_HOME=/usr/local/cuda-12.6`。
2. **补齐 NAS 全格式图像解码链路**：
   - 安装并验证 `pillow-heif`（处理 iPhone `.HEIC/.HEIF` 及 HDR/Display P3 转标准 sRGB）。
   - 安装并验证相机 `RAW`（`.CR2/.CR3/.NEF/.ARW/.DNG`）**内嵌 JPEG 预览流快速提取**（耗时 `< 10ms`，不走慢速全量 RAW 渲染）。
3. **规划本地 NVMe 数据目录**（利用 `/dev/nvme0n1p1` 剩余 `162 GiB`）：
   - 划分 `data/models/`（权重与 TRT Engine）、`data/cache_work/`（1280px 工作图）、`data/thumbs/`（前端展示缩略图）、`data/db/`（SQLite + LanceDB）。

### 交付物
- 隔离好的运行环境 + `scripts/check_env.py`（自动校验 Orin GPU 可用性、TensorRT 10.3 FP16 构建、OpenCV import、HEIC/RAW 解码耗时、当前统一内存水位）。

### 验收标准
- `python scripts/check_env.py` 全部绿灯，GPU FP16 张量推理正常，无 NumPy ABI 报错，HEIC/JPG/PNG/RAW 样本均可正确解码转正（EXIF Orientation）。

---

## Phase 1：解耦骨架、双层数据模型与多尺度工作图预处理（预计 1 天）

### 详细设计过程
1. **搭建目录骨架与双配置文件**：
   - `configs/models.yaml`：配置模型 ID、`local://`（单进程共享 CUDA）或 `http://`（远程节点）路由、输入分辨率、Batch Size、空闲卸载秒数。
   - `configs/taxonomy.yaml`：外置 9 大类别正向 Prompt、**6 组门禁负向对抗词（灵长类/其他动物/花卉植物/雕像玩偶/二次元与屏幕印刷品）**、**跨类抑制开关**（如 `手机截图` 抑制 `人物/风景/旅游`）、常驻地白名单与距离阈值。
2. **固化解耦抽象接口 (`src/providers/base.py`)**：
   - 定义 `EmbeddingProvider`、`FaceProvider`、`TextDetProvider`、`VerifierProvider` 四个标准抽象基类与内部 DTO，确保核心层不出现任何具体模型库（如 `transformers`/`insightface`）的依赖。
3. **实现防重算数据库层 (`src/core/db.py` + `src/core/vector_store.py`)**：
   - 落实 `photos`（`blake3` 内容哈希主键）与 `photo_files`（路径映射）双表分离：支持跨目录重复文件去重、文件夹改名秒级迁移。
   - 落实 `photo_signals` 与 LanceDB 按 `model_id` 隔离。
   - 落实 `photo_tags` 的 `state ('active' | 'rejected')` + `is_user_override = 1`，确保**人工删除误判标签后重算绝不复发**。
4. **实现 NAS 安全扫描与保真工作图生成 (`scanner.py` + `thumbnails.py`)**：
   - 内置 NAS 系统垃圾目录黑名单：`@eaDir`、`.@__thumb`、`#recycle`、`.Trash*`、`.DS_Store` 以及 Apple Live Photo 伴生 `.MOV` 去重过滤。
   - 内置 **NAS 挂载掉线熔断**：挂载目录不可达或文件数异常骤降 `> 50%` 时拒绝标记 `is_missing`。
   - **保真多尺度工作图**：统一生成长边 `1280px` 工作缓存图；对 `max(w,h)/min(w,h) > 2.2` 的超长图，保持短边 `≥ 720px` 并生成「顶部状态栏区 + 中部内容区」双切片供视觉编码器使用。

### 交付物
- 核心骨架代码、YAML 配置文件、SQLite + LanceDB 存储层、多格式预处理模块及配套单元测试。

### 验收标准
- 模拟将测试文件夹改名或复制重复图片，验证数据库仅生成 1 条 `photo_id` 记录。
- `1080×6000` 超长手机截图与 10 人合照生成的缓存工作图中，顶部电量栏文字与合照单人五官依然清晰可辨。
- 单元测试验证：`state='rejected', is_user_override=1` 的标签在重新写入自动融合结果时保持被剔除状态。

---

## Phase 2：单 Context 模型加速与 Pass 1 时空旅游聚类（预计 1.5~2 天）

### 详细设计过程
1. **`SigLIP 2` 拆分导出与 TensorRT 10.3 FP16 引擎构建 (`siglip_provider.py`)**：
   - 将 `SigLIP 2 SO400M-patch14-384`（同时支持配置切换 `Base-patch16-224`）的 **Vision Tower** 构建为 TensorRT FP16 Engine。
   - 编写 Prompt 预编译逻辑：读取 `taxonomy.yaml` 计算所有类别及对抗 Prompt 的归一化文本向量，缓存为本地张量文件（按文件哈希校验自动更新），随后**立即释放 Text Tower 内存**。
2. **人脸检测与几何门禁 1 (`scrfd_provider.py`)**：
   - 部署 `SCRFD-10G`（`640×640` / `960×960` FP16），与 Vision Tower 共享同一 CUDA Context。
   - 实现门禁 1：置信度过滤、框短边像素下限、宽高比约束、**5 关键点拓扑合理性校验**（拦截不规则对称花瓣与杂物）。
3. **轻量文本布局检测 (`ocr_det_provider.py`)**：
   - 部署 `PP-OCRv5 mobile_det`（仅跑 Det 框检测，不跑文字识别），输出文本行数、覆盖密度、水平框对齐度与宽高规律（用于精准区分「微信保存的生活照片」、「手机截图」与「纸质文档」）。
4. **Pass 1 全局规则与多常驻地旅游会话聚类 (`exif_rules.py` + `trip_cluster.py`)**：
   - 清洗非法 GPS（如 `(0,0)` Null Island 及半球符号错误）。
   - **多常驻地自动发现**：按空间网格（~15km）统计照片跨越的独立月份/周数，自动将家庭住址、老家、历史居住地全部识别为常驻地（避免回老家或搬家后全变旅游照）。
   - **行程会话切分（Trip Session）**：识别离开所有常驻地 `> 60km` 的连续时间段写入 `trips` 表；仅允许该时间窗内**具有相机 EXIF 且非截图/非文档**的无 GPS 照片继承行程属性，并支持可选的目录名关键词增强。

### 交付物
- 三个 GPU 加速 Provider、`scripts/export_trt.py`、`scripts/benchmark.py` 及多常驻地旅游聚类模块。

### 验收标准
- 在 Orin 16GB 上运行 `scripts/benchmark.py`：全套常驻推理进程 + Core 进程总内存占用 **≤ 3.5 GB**，无页面缓存抖动导致的 CUDA OOM。
- 用包含“双城生活 + 异地旅行 + 出发当天在家截屏”的模拟时间线测试 `trip_cluster.py`，验证常驻地不误报、当天在家截屏不被传染为旅游照。

---

## Phase 3：分组对比度门禁、跨类抑制与 9 分类融合标定（预计 1.5~2 天）

### 详细设计过程
1. **准备本地高价值难例评测集 (`tests/fixtures/`)**：
   - **核心负样本（防误检）**：向日葵/雏菊/绣球花特写、猴子/猩猩/狒狒正脸与背影、猫狗正脸、雕塑/石像/手办/人体模特、动漫/插画头像、带人物封面的书本/海报/身份证件、带真人头像的微信/小红书手机截图、社交软件保存的无 EXIF 风景网图、动物园野生动物（防误入宠物）。
   - **核心边界正样本**：10 人以上远景合照、单人前景打卡 + 远处游客路人、逆光/侧脸/唯美背影人像、斜拍合同/发票/会议白板 PPT、长截图、公园人像（背景有树有天，防误标植物/天空主体）、纯花卉特写、晚霞星空。
2. **实现门禁 2（Crop 分组对比度 Softmax 竞争）**：
   - 基于 `1280px` 工作图将门禁 1 候选框外扩 `1.8x` 裁剪，批量送入 `SigLIP 2 Vision Tower`。
   - 计算 6 个互斥组（`G_human` vs `G_primate` / `G_animal` / `G_flora` / `G_artificial` / `G_2d_media`）的组间温度缩放 Softmax 与绝对 Logit 裕度，输出 `accept` / `reject(带具体负向组标签)` / `ambiguous(入灰区队列)`。
3. **实现多标签融合与跨类抑制引擎 (`src/core/fusion.py`)**：
   - 执行跨类抑制矩阵：高置信 `手机截图` 与 `文档` 自动抑制生活 `人物/合照/风景/天空/旅游` 误污染。
   - 执行合照路人过滤法则（第二大人脸面积比 + 多人中位数规则）。
   - 执行 `植物` 与 `天空` 的**主体显著度约束**（上半区天空复核、大面积人像背景压制）。
   - 每个命中/抑制结果均写入结构化 `evidence_json`（例：`{"rejected_faces": [{"reason": "G_primate", "prob": 0.91}]}`），一目了然。
   - 预留 `calibration.py` 插件点：若存在已训练的轻量线性校准头（Linear Probe），可无缝叠加在冻结向量上输出校准后概率。
4. **量化评测与阈值迭代 (`scripts/eval_hard_cases.py`)**：
   - 输出 9 大类别的 Precision / Recall / F1 及所有错分样本可视化诊断清单，精细校准 `taxonomy.yaml`。

### 交付物
- `src/core/fusion.py`、`scripts/eval_hard_cases.py`、标定后的 `configs/taxonomy.yaml` 与评测报告。

### 验收标准
- 难例评测集中：
  - **花朵/植物 → 人物/人脸 误检率 = `0%`**；
  - **猴子/灵长类 → 人物 或 宠物 误检率 `< 2%`**（极个别模糊样本仅允许进入 `review_queue`，不得直接放行）；
  - **带人像的手机截图 / 纸质印刷品 → 生活人物 误混入率 `< 2%`**；
  - **单人照 + 远景路人 → 合照 误检率 `< 3%`**；
  - 核心类别整体 Precision `≥ 95%`。

---

## Phase 4：异步批处理流水线、灰区 VLM 复核与解耦 API（预计 1.5 天）

### 详细设计过程
1. **实现两阶段断点续跑流水线 (`src/worker/pipeline.py`)**：
   - Pass 1 全目录扫描建档与行程聚类 → Pass 2 动态微批（Micro-batch）GPU 推理 → Fusion 落库。
   - 异常单图隔离（损坏图片记 `status='error'` 不中断整批任务），SQLite 记录进度支持随时中断重启续跑。
   - 支持**仅重跑 Fusion（`POST /api/v1/admin/refuse`）**：修改 `taxonomy.yaml` 后几秒内重算几万张照片的最终标签，零 GPU 推理消耗。
2. **实现灰区 VLM 懒加载复核 (`src/providers/vlm_provider.py`，可配置开关)**：
   - 当主扫描批次结束且 `review_queue` 非空时，临时卸载 `SigLIP 2` 或在内存余量安全时加载 4-bit 轻量 VLM（`Qwen3-VL-2B` / `SmolVLM2-2.2B`），逐条清空灰区冲突样本后立即彻底卸载并调用 `torch.cuda.empty_cache()` / 进程回收。
3. **实现面向前端完全解耦的 REST API (`src/api/`)** 与 **个人数据线性校准脚本 (`scripts/train_probe.py`)**：
   - 完成全部查询、增量扫描、人工标签增删锁定（`active` / `rejected`）、自然语言语义搜图接口。
   - 提供 `train_probe.py`：未来当你积累了一批人工纠偏样本后，无需换大模型，3 秒钟即可在现有向量上训练出贴合你个人相册习惯的轻量校准层。

### 交付物
- FastAPI 服务端、两阶段异步 Worker、灰区 VLM 复核器、线性校准训练工具。

### 验收标准
- 对 1,000+ 张混合真实照片库完成全自动两阶段分类、标签筛选、自然语言搜图与人工剔除锁定测试。
- 压测期间系统可用统一内存始终留有 `≥ 2.5 GiB` 安全余量，桌面与系统服务不卡顿。
- VLM 复核完成后自动释放内存回到基线水位。

---

## Phase 5：无痛换模型演练与 Docker 生产化部署（预计 1 天）

### 详细设计过程
1. **模型热替换与影子重索引演练**：
   - 在不改动任何 API DTO 和前端调用的前提下，在 `models.yaml` 注册第二个主干（例如 `siglip2_base_fp16` 与 `siglip2_so400m_fp16` 互换），调用 `/api/v1/admin/reindex` 完成后台影子重索引。
   - 对比两个 `model_id` 在人工黄金集上的准确率，一键切换生效模型并验证秒级回滚能力，验证所有 `is_user_override = 1` 的人工标签完好无损。
2. **容器化与生产守护 (`docker/docker-compose.yml`)**：
   - 配置 NVIDIA Container Runtime (`runtime: nvidia`)、NAS 目录 `:ro` 只读挂载、NVMe 持久化卷、内存硬上限保护与自动重启策略。
   - 补充日常运维手册（新增第 10/11 个自定义分类的操作步骤、定时增量扫描配置、远程 GPU 节点扩展方法）。

### 交付物
- `docker/docker-compose.yml`、模型无感切换验证报告、完整运维手册。

### 验收标准
- 容器一键拉起并通过端到端冒烟测试。
- 完成“零前端改动切换底层视觉模型 + 保留全部人工正负纠偏记录”的实测验收。

---

## 风险与应对预案（更新版）

| 风险点 | 具体表现 | 架构应对措施 |
| :--- | :--- | :--- |
| **Jetson 多进程显存碎片与 Context 膨胀** | 拆成多个 GPU 微服务会白白吃掉 >1GB 统一内存甚至触发 `nvmap` 分配失败 | 逻辑上用 `Provider` 接口解耦，物理上本机共用**单推理 Worker 进程 + 单 CUDA Context**；同时启动预编译 Prompt 后卸载 Text Tower |
| **小缩略图毁掉合照与长截图** | `384px` 缩略图下合照人脸仅十几像素、长截图宽度压扁无法识字 | 升级为 `1280px` 保真工作图缓存 + 超长图短边保护（`≥ 720px`）与顶部/中部双窗口切片 |
| **截图/海报里的人脸污染生活人物相册** | 截图或书本封面上的真人脸同样能过人脸检测 | 引入**跨类抑制矩阵**（截图/文档默认抑制生活人物/风景/旅游）+ 门禁 2 专设 `G_2d_media`（屏幕/印刷品/二次元）负向竞争组 |
| **双城生活/探亲与当天截图污染旅游照** | 单一常驻地导致回老家全算旅游；同日时间窗把在家截屏传染为旅游 | Pass 1 全局多常驻地网格识别（按跨月活跃度）+ 行程会话（Trip Session）边界切分 + 非相机照片排除传染 |
| **NAS 挂载意外断开或目录大规模改名** | 断连误把全库照片删空；改文件夹名导致几万张图重新跑 GPU | 挂载掉线熔断机制 + `photo_files`（路径）与 `photos`（`blake3` 内容哈希）双表解耦，改名零重算 |
| **人工删掉的误判标签在重算后“死灰复燃”** | 物理删除标签行后，下次调规则重算又被模型重新打上 | `photo_tags` 引入 `state='rejected'` + `is_user_override=1` 负向锁定，并自动沉淀为回归评测黄金集 |

---

## 待你确认的启动项

审阅修订后的计划后，请告诉我以下偏好即可开始进入 **Phase 0 & Phase 1** 实施：

1. **开发期运行方式**：先用 **本地隔离 Python 虚拟环境** 快速跑通 Phase 0~3 精度验证、最后在 Phase 5 封入 Docker（推荐，调试最快），还是从 Phase 0 起就全程在 Docker 容器内开发？
2. **工作图缓存策略**：`1280px` 工作缓存图是**长期保留在本地 NVMe**（约 100KB/张，未来换新模型重索引时无需再读 NAS 机械盘，速度极快），还是推理完后自动清理、只留 `384px` 小缩略图省空间？
3. **跨类抑制默认行为**：当一张图被确认为**手机截图**（比如小红书保存的风景截屏或带真人网红的截屏）时，默认**不打** `风景` / `人物` 标签（保持生活相册纯净）——这个默认规则是否符合你的预期？
