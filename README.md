# Volumetric Mesh Groom (`mesh_to_groom`)

Blender 5.3+ 原生扩展插件（Extension）：将雕刻或 AI 生成的多边形发块网格（Tripo / Meshy / ZBrush / Blender Sculpt `.glb` / `.fbx` / `.obj`）一键转换为**四层三维体积填充、零内腔断茬、带 UV 代理头皮与非破坏修改器栈**的 Blender 原生可雕刻毛发曲线（`CURVES`）。

## 核心特性

- **任意比例、位置与朝向自适应**：自动识别模型正脸开口方向（`Auto` / `-Y` / `+Y` / `+X` / `-X`），兼容 `1.0 m` AI 归一化发模与 `0.24 m` 真人比例站姿角色发模。
- **内腔闭合衬壁自动剔除**：自动排除闭合发壳内部朝内/被遮挡的内衬壁面，采用局部球面经线圆弧发根起拱，杜绝横跨颅腔的斜拉乱丝。
- **长发连续颅区铺发（1.3.0）**：从有支撑的发壳测量连续覆盖面，颅区留出独立父发配额、外层发束贴入覆盖面，GN 子发沿局部切平面分开。下方卷束保留局部导线，短发维持原解算路径。
- **双侧高扎发（1.4.0）**：通过上侧扎点和中央发壳推断颅区及脸部开口，不依赖发色。沿原发束表面追踪发丝，使用 UV 头皮上的两个紧凑根区；短后颈保留不透明头皮与双面发丝覆盖。
- **香槟金预设（1.4.0）**：侧栏材质模式选择「香槟金」，或用 `GroomConfig(shader_mode="GOLDEN_CHAMPAGNE")`；保留逐丝色差、金色高光与暖蜜色内层。
- **扎点与刘海联动（1.4.1）**：颅顶沿头皮收向两个扎点，后颈下方保留自然垂落。刘海按同一方向场梳理，保留原发片自由端和两侧卷束。
- **自然中分与分层（1.5.0）**：保留源发模的圆顶，仅在中分处做浅凹槽。刘海和脸侧发束独立分层；双马尾两侧沿头皮收向扎点，后脑中央保持连贯。长发子发在局部切线截面内立体散布。
- **可选角色头模精确避让与缩裹绑定**：支持指定角色头模（`Character Head`），实现零裁剪平滑排斥（`face_trimmed_strands = 0`）与一键缩裹 + 刚体跟随绑定。
- **侧边栏实时造型与材质面板**：在 `3D 视图 > N 面板 > 毛发 Groom` 内直接调节 `Density`、`Radius Scale`、`Clump`、`Flyaways`，支持意式深棕琥珀挑染、自定义三段渐变与 Chiang 物理黑色素模式，一键进出 `SCULPT_CURVES` 梳发及导出 `.abc`。

## 打包与安装

在项目目录运行 `python build.py`，Windows 安装包为 `dist/mesh_to_groom-0.4.0-windows-x64.zip`。在 Blender 5.3 的 Extensions 中选择 Install from Disk 安装。

v0.4.0 使用原生 ABI 101。先在 `Groom | Scalp` 到发梢之间建立完整导发，再沿平行传输的导发截面采样每根发丝的三维偏移。发丝的 `xpbd_bind_u` 保留同一条导发的弧长坐标。独立的 `xpbd_surface_hold` 按实际长度平滑退出贴头皮区域。默认渲染带根色的哑光 UV 头皮。

扎发的三维收束位置使用曲线域的 `xpbd_tie_group` 和 `xpbd_tie_index`，分别记录束组和最后一个贴头控制点。`xpbd_tail_u` 按束的共同纵向截面对齐不同长度的发丝。`xpbd_structure_id` 将雕塑发绺、辫股及发尾外层绑定到各自的单条宏观导发。`xpbd_structure_mount` 记录额外的局部附着点。烘焙时保留 `xpbd_surface_hold` 完全固定的前缀，释放段以实际弧长过渡到随导发动摆的局部造型。为旧版文件重新添加 Hair Dynamics 时，会从已有的导发和渲染发丝生成这些字段。

原生烘焙需要支持雕塑发绺与真实重力摆锤模式的 GPU XPBD Cloth 1.0.4（`HAIR_GUIDE_BAKE_ABI = 4`）。启用两个扩展，生成新发型并在 Groom 面板添加 GPU Hair Dynamics。默认使用 1,536 根导发、16 个采样点、2 个硬固定点及 0.85 的内禀曲率保持系数（配合 `XPBD_HAIR_FLAG_REST_CHORDS` 与向量化成束平行输运稳定器 `HairBundleStabilizer`）。修改器按 Finish → UV Deform → GPU Hair Dynamics 排列。将帧段和碰撞体设好后，在 GPU XPBD 中运行 Bake GPU Cache。
