# Roadworld 视觉参考与取舍

目标是让第一次进来的研究者认得一个地方，接着可以从同一时刻改变驾驶决策，回到几何、标线和传感器证据。驾驶画面、自由观察、控制器实际收到的相机、物理接触面各有用途，产品应让人看清当前是哪一个。

## 社区作品怎么用

从 [社区整理](https://github.com/flowith-ai/awesome-gpt-6.3-astra)、[Astra Atlas 的 GPT-6.3 标签页](https://carpentry-liu.github.io/awesome-astra-3d/?q=GPT-6.3+Astra&order=newest#collection) 与 [Three.js 中文社区](https://threejs.cc/topic/gpt-6-3-astra/) 交叉找入口。集合收录和模型标签都取自维护者，无法由最终网页反推生成方式。一条作品在多个集合出现只计一次。

| 样本 | 实际看到的内容 | 在道路工具中的用法 |
| --- | --- | --- |
| [Sunwind](https://sunwind-cycling-h7k9.tokengremlin.chatgpt.site/) | 本机打开骑行画面，远山、树、交通设施随着机位产生不同视差 | 驾驶位看远处的道路走向，别让 HUD 挡住前车、路侧或近处标线 |
| [Sunbreak GT](https://sunbreak-gt.vercel.app/) | 本机看了行驶画面和路面反射 | 利用天光、车身反射、湿度变化读出材质。湿润的外观不足以推断轮胎摩擦 |
| [TreeGen](https://github.com/samg-coder/ProcThreeTree) | 看了项目说明中的分枝、材质与分级显示 | 检查近处枝干、叶片剪影、远处树冠密度，保留测得树位与推定冠形的区别 |
| [桃花源记制作记录](https://github.com/JimLiu/taohuayuan/blob/main/blender/notes/iterations.md) | 阅读镜头与迭代记录 | 同一地点固定视角复看，记录失效和调整前后，避免只留下最好的一帧 |

也遇到缺少可用 WebGPU 或只有空白界面的样本，未把它们算作观看成功。没有移入示例工程的场景、模型、纹理或控制器。世界库与两种工作视图延续 Roadworld 自己的闭环流程。

## 苏黎世的画面核验

市政 [3D Mesh 2025](https://data.stadt-zuerich.ch/dataset/geo_3d_mesh_2025_stadt_zuerich) 由正射、倾斜摄影和激光资料生成。发布方将它标作概念验证产品。Utoquai 的首轮原始网格检查中，斜俯机位足以辨认酒店的转角、窗列和湖畔浴场。降至车辆高度后，局部出现嵌在沥青里的车顶、倾斜的树干和弯曲的橱窗。两种机位都需要保留。

- **近景**。看轮胎下方、车道分界、路缘、人行横道、轨槽、杆件和树荫。测量分辨率与模型几何精度分列。
- **街道**。看底商开口、窗列、树位、桥面与码头。屋顶和街道高度来自各自数据。遮挡后的细部须单独说明依据。
- **远眺**。用两岸、桥和城市轮廓定位。相机能飞到的地方未必有可供轮胎接触的路面。
- **实验**。把驾驶决策、控制延迟、几何负对照分开。视觉补充不能改写实测传感器记录。

地标参照包括 [Bellerive 酒店沿革](https://www.ameroncollection.com/de/zuerich-bellerive-au-lac/unser-gaesteversprechen/geschichte)、[Utoquai 浴场平面图](https://www.stadt-zuerich.ch/content/dam/web/de/stadtleben/sport-und-erholung/dokumente/badeanlagen/situationsplan-utoquai.pdf)、[湖东历史景观](https://www.stadt-zuerich.ch/content/dam/web/de/stadtleben/sport-und-erholung/dokumente/parkanlagen/gartendenkmal-rechtes-zuerichseeufer.pdf) 与 [Bellevue 广场说明](https://www.stadt-zuerich.ch/dam/web/de/planen-bauen/bauvorschriften-und-planerische-grundlagen/dokumente/gruen-freiraeume/beilage-praxisleitfaden-fp-freiraumbeschriebe.pdf#page=12)。用于核对，不作为可分发的贴图素材。
