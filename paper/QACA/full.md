# Quantifying and Alleviating Co-Adaptation in Sparse-View 3D Gaussian Splatting

Kangjie Chen1∗ Yingji Zhong2 Zhihao Li3 Jiaqi Lin1 Youyu Chen4 Minghan Qin1 Haoqian Wang1†

1Tsinghua University 2HKUST 3Huawei Noah’s Ark Lab

4Harbin Institute of Technology

# Abstract

3D Gaussian Splatting (3DGS) has demonstrated impressive performance in novel view synthesis under dense-view settings. However, in sparse-view scenarios, despite the realistic renderings in training views, 3DGS occasionally manifests appearance artifacts in novel views. This paper investigates the appearance artifacts in sparse-view 3DGS and uncovers a core limitation of current approaches: the optimized Gaussians are overly-entangled with one another to aggressively fit the training views, which leads to a neglect of the real appearance distribution of the underlying scene and results in appearance artifacts in novel views. The analysis is based on a proposed metric, termed Co-Adaptation Score (CA), which quantifies the entanglement among Gaussians, i.e., co-adaptation, by computing the pixel-wise variance across multiple renderings of the same viewpoint, with different random subsets of Gaussians. The analysis reveals that the degree of coadaptation is naturally alleviated as the number of training views increases. Based on the analysis, we propose two lightweight strategies to explicitly mitigate the coadaptation in sparse-view 3DGS: (1) random gaussian dropout; (2) multiplicative noise injection to the opacity. Both strategies are designed to be plug-and-play, and their effectiveness is validated across various methods and benchmarks. We hope that our insights into the co-adaptation effect will inspire the community to achieve a more comprehensive understanding of sparse-view 3DGS.

# 1 Introduction

Recent advances in 3D Gaussian Splatting (3DGS) [1] have demonstrated remarkable capabilities for photorealistic novel view synthesis in dense-view settings. However, under sparse-view supervision, 3DGS often suffers significant performance degradation in novel view rendering, manifesting as artifacts caused by incorrect geometry or appearance distribution due to limited supervision from training views. Existing works mainly improve sparse-view 3DGS through geometry regularization, such as monocular depth constraints [2, 3, 4, 5, 6, 7, 8, 9], matching-based point initialization [10], and dense point initialization [11, 12]. Although these methods achieve improvements by enhancing geometric accuracy, few have investigated appearance artifacts in sparse-view 3DGS. These artifacts, often overlooked, are common in novel view rendering and typically manifest as occasional color outliers—colors not belonging to the scene—as illustrated in Figure 1. In this paper, we focus on analyzing and mitigating appearance artifacts in the novel view rendering of sparse-view 3DGS.

We begin our analysis by revisiting the rendering characteristics of 3DGS. In the splatting process, each pixel receives contributions from multiple Gaussians projected onto its corresponding tile on the

![](images/fcda87ce7c7dbb7dc0c78d1f1e6b0d6e514e6797bca112c4dba649a1126fcba8.jpg)  
Why do we see colors that don't belong to the scene?   
Figure 1: Appearance artifacts in sparse-view 3DGS. In novel view rendering, the optimized 3DGS occasionally produces colors that do not match the scene’s true appearance distribution.

image plane [1]. This multi-Gaussian composition is a fundamental characteristic of 3DGS, enabling effective appearance modeling under dense-view settings. However, it also introduces potential entanglement between Gaussians, especially when they are jointly optimized to fit overlapping pixel regions in the training views. In sparse-view scenarios, such entanglement becomes problematic—multiple Gaussians with divergent colors may aggressively collaborate to fit limited training pixels, ignoring the true underlying appearance distribution. Here, we refer to this entanglement as co-adaptation in 3DGS, and hypothesize that appearance artifacts in sparse-view novel view synthesis are closely related to excessive co-adaptation.

To validate our hypothesis, we propose a metric to quantify the level of co-adaptation across Gaussians, namely the Co-Adaptation score (CA). Specifically, we randomly select subsets of Gaussians using dropout and render the same target view multiple times. The CA score is computed as the average per-pixel variance across these renderings. In the appendix, we further provide a theoretical derivation showing that the CA score directly reflects the coupling between the color and opacity attributes of Gaussians. Empirically, we observe that the CA score decreases as the number of training views increases. This suggests that the degree of co-adaptation in 3DGS tends to be naturally suppressed as the training data becomes denser. This observation inspires us to further investigate whether explicitly reducing co-adaptation in sparse-view 3DGS can improve novel view rendering quality.

To mitigate co-adaptation in sparse-view 3DGS, we propose two simple yet effective strategies. (1) We apply dropout during training by sampling a subset of Gaussians, disrupting excessive entanglement among Gaussians. (2) We inject multiplicative noise into the opacity parameters throughout training, perturbing each Gaussian’s contribution to the rendered pixel. Unlike perturbing position or color, which can harm convergence, or perturbing scale, which tends to cause blurring, opacity noise provides softer, more targeted regularization by destabilizing the reliance structure among co-adapted splats. Both strategies are plug-and-play, and their effectiveness is validated across various methods and benchmarks in the experiment section.

To summarize, our contributions are as follows: (1) We analyze the source of appearance artifacts and identify the entanglement among Gaussians as the performance bottleneck for sparse-view 3DGS. (2) We propose a metric of Co-Adaptation Score (CA), to quantitatively measure the entanglement among Gaussians in sparse-view 3DGS. (3) Based on the analysis and the proposed metric, we further propose two plug-and-play training strategies that can suppress co-adaptation among gaussians, i.e., random gaussian dropout and multiplicative noise injection, whose effectiveness is validated across various methods and benchmarks.

# 2 Related Work

3D Gaussian Splatting under Sparse Views. Recent studies have explored a variety of strategies to improve 3D Gaussian Splatting (3DGS) [1] under sparse-view supervision. Some approaches [2, 3, 4,

5, 6, 7, 8, 9] incorporate external geometry priors, typically from monocular depth estimators [13, 14], to enforce multi-view depth consistency and enhance geometric fidelity. Other works [15, 16, 17, 18, 19, 20, 21] leverage generative priors from diffusion models to synthesize plausible unseen views or guide view-dependent effects. In addition, other methods [10, 22, 23] introduce self-supervised or physically motivated regularization strategies, such as opacity decay, binocular-guided photometric consistency, and dual-model co-regularization, to suppress floating artifacts and improve geometric consistency. Additionally, a separate line of work [4, 6, 24, 25, 26, 27, 28, 29, 30] departs from per-scene optimization by training neural predictors across large-scale data to directly infer 3DGS representations from sparse inputs. Recent works [31, 32] have also explored dropout-based strategies for improving sparse-view 3DGS performance. While both of them report clear improvements, they attribute the effectiveness of dropout to empirical factors—such as reducing overfitting through fewer active splats [31], or enhancing gradient flow to distant Gaussians [32]. In contrast, our work identifies and formalizes co-adaptation suppression as the key underlying mechanism, offering a more principled explanation for why dropout benefits sparse-view generalization in 3DGS.

Co-Adaptation in Neural Networks. Co-adaptation describes the tendency of neurons in neural networks to become overly dependent during training, leading to overfitting and poor generalization. This issue was first highlighted by Hinton et al. [33], who proposed Dropout to mitigate such dependency by randomly deactivating neurons. Subsequent stochastic regularization methods [34, 35, 36, 37, 38, 39, 40] further promote feature diversity through randomization, consistency enforcement, or latent-space mixing. Beyond empirical methods, theoretical studies [41, 42, 43] have analyzed coadaptation’s negative impact on generalization, linking it to sharp loss minima [41], low sensitivity to perturbations [42], and poor uncertainty estimation [43]. While these insights have been validated in classification and regression tasks, their implications for structured prediction like 3D reconstruction remain underexplored. Our work extends this investigation to 3D Gaussian Splatting, revealing similar interdependencies among spatial Gaussians and showing that dropout and opacity noise effectively mitigate co-adaptation under sparse-view supervision.

# 3 Co-Adaptation in Gaussian Splatting

In this chapter, we investigate co-adaptation in 3D Gaussian Splatting (3DGS) [1], which significantly affects generalization under sparse-view settings. First, we explain co-adaptation in 3DGS and analyze why excessive co-adaptation leads to artifacts in novel view synthesis. Then, we propose a metric to quantify co-adaptation via variance across dropout-rendered outputs. Based on this metric, we make empirical observations about co-adaptation in 3DGS. Finally, we introduce two simple strategies to explicitly mitigate co-adaptation: dropout regularization and opacity noise injection.

# 3.1 Characterizing Co-Adaptation

Unlike explicit spatial representations [44, 45, 46] that define fixed scene geometry, 3DGS represents scenes as a set of view-dependent Gaussians without explicit surface definitions. This allows 3DGS to model flexible, appearance-driven representations that adapt to different viewpoints. Specifically, 3DGS renders images by projecting 3D Gaussians onto the image plane and blending their contributions using differentiable alpha compositing. The color of each pixel $u$ is computed as:

$$
C (u) = \sum_ {i \in \mathcal {N} (u)} c _ {i} \alpha_ {i} \prod_ {j = 1} ^ {i - 1} \left(1 - \alpha_ {j}\right), \tag {1}
$$

where $\mathcal { N } ( u )$ denotes the set of Gaussians projected to pixel $u$ , sorted by depth. Each $\alpha _ { i }$ is the projected opacity of the $i$ -th Gaussian, serving as its blending weight. As shown in Equation 1, the perceived color $C ( u )$ depends on the specific combination of Gaussians $\mathcal { N } ( u )$ along the rendering ray. While this cooperative blending mechanism makes 3DGS highly effective in fitting the appearance of training views, its optimization objective focuses solely on minimizing the discrepancy between the rendered images and the ground-truth views. Specifically, 3DGS optimizes the Gaussian set $\mathcal { G }$ to minimize the reconstruction loss over training views $\mathcal { V } _ { \mathrm { t r a i n } }$ :

$$
\mathcal {G} ^ {*} = \arg \min  _ {\mathcal {G}} \sum_ {v \in \mathcal {V} _ {\text {t r a i n}}} \mathcal {L} (R (\mathcal {G}, v), I _ {v}), \tag {2}
$$

where $R ( \mathcal G , v )$ represents the rendered image from view $v$ using $\mathcal { G }$ , and $I _ { v }$ is the ground-truth image. The loss $\mathcal { L }$ supervises only the rendered outputs, without imposing any explicit internal constraints

![](images/c29fe85ffb4c6e42e6b806fea72f5596dbef370e22f7c65308f4505740f155b0.jpg)

![](images/464a32602508ee71e2a1bc214e289f3b27a5c3435cf3080310f24cc37fb5d0a0.jpg)

![](images/901c374678512fc603a628c6a0113ef9447af1543ae08f1d9644fb153ccd3763.jpg)

![](images/daafb94fdd6bbd4ebd81a9ea75b027c29addbe654e317d608d12d179648a3ab0.jpg)  
Figure 2: Visualization of 3DGS behaviors under different levels of co-adaptation. Thin gray arrows indicate training views, bold arrows indicate a novel view. Green arrow denotes correct color prediction, while red indicates color errors. (a) Simulates a 3DGS model trained with dense views, where Gaussian ellipsoids contribute evenly to pixel color across views, resulting in accurate rendering from the novel view. (b)(c)(d) Simulate various cases of 3DGS trained under sparse-view settings. (b) and (c) show that co-adaptation in the training views — where Gaussians contribute unequally to pixel colors — results in thin and thick artifacts under novel views. (d) shows a highly co-adapted case where multiple Gaussians with distinct colors collectively overfit a single grayscale pixel in the training view, resulting in severe wrong color artifacts under the novel view.

on the Gaussian parameters such as position, shape, color, or opacity. As a result, multiple Gaussians can easily form tightly coupled combinations to fit each pixel in the training views. This dependency becomes especially problematic under sparse-view supervision (see Figure 1), where the model tends to overfit fragile Gaussian configurations that fail to generalize to novel views.

Figure 2 further illustrates this phenomenon, showing how diverse Gaussians with different colors collaborate to reproduce grayscale pixels in training views, yet produce inconsistent colors in unseen views. We refer to this phenomenon as co-adaptation. To systematically understand and mitigate this effect, it is essential to establish a quantitative metric that captures the severity of co-adaptation.

# 3.2 Quantifying Co-Adaptation

To quantitatively analyze co-adaptation in 3D Gaussian Splatting, we define a co-adaptation score for each target viewpoint. The key idea is that if a set of Gaussians are overly dependent on each other, then randomly removing part of them during rendering will lead to unstable outputs. Specifically, we randomly drop $50 \%$ of the Gaussians and render the target view using only the remaining ones. We repeat this process multiple times and measure the variance across the rendered results.

![](images/a1488e2a64c6066cef5457b2bd7e351c1319354ab5842e5e15aebdfc1d80f8c7.jpg)  
Figure 3: Illustration of Co-Adaptation Score (CA) Computation. Higher CA scores indicate more inconsistent renderings, suggesting stronger co-adaptation effects. Lower CA scores reflect more stable and generalizable representations.

To focus on regions where Gaussians contribute meaningfully, we define the visible region as the set of pixels whose accumulated alpha-blending weight exceeds a threshold of 0.8 in each rendering. The final co-adaptation score is computed as the average pixel-wise variance within the intersection of these visible regions across all $K$ random dropout renderings. Formally, the score for a given viewpoint $v$ is defined as:

$$
\operatorname {C A} (v) = \frac {1}{| \Omega_ {v} |} \sum_ {u \in \Omega_ {v}} \operatorname {V a r} \left(I _ {u} ^ {(1)}, \dots , I _ {u} ^ {(K)}\right), \tag {3}
$$

where $I _ { u } ^ { ( k ) }$ denotes the color at pixel $u$ in the $k$ -th dropout-rendered image. To ensure that comparisons are made over consistently visible regions, we define $\begin{array} { r } { \Omega _ { v } = \bigcap _ { k = 1 } ^ { K } \Big \{ u \Big | \alpha _ { u } ^ { ( k ) } > 0 . 8 \Big \} } \end{array}$ denotes the set

![](images/37f6ed677b54d754cd9499ce1ba5f74c6c7dd2781f8e8c1372bda071a9bd63e1.jpg)

![](images/3099a1a75b14e878b20b2dd93e61a54cbb9dac0aa9c82a877545d087a606ecbf.jpg)

![](images/85c55e4b8819ef586e8027db1f749cd8c5a3905d84c0c63d33c4450e27674a8c.jpg)

![](images/1fcba1632a66ea95e20ac547e21d7a31aea7e5051028649fda1e68730750fd5e.jpg)  
Figure 4: Comparison of co-adaptation strength (CA), GS count and reconstruction quality under varying numbers of training views. (a-b) CA measured as pixel-wise variance for DNGaussian and Binocular3DGS on three target view types: extrapolation (far), interpolation (near), and training. (c) Gaussian count (left axis, in thousands) and average PSNR (right axis, in dB) for both methods. All plots are shown as functions of input view counts, based on the LLFF “flower” scene.

![](images/7ca9dc40946498bdfa981e98614b3f9126a937db33e62f19803bfeb374bc8a3d.jpg)

![](images/56a4c5db7afc75013b39d377f0e58f9d366632779a0a3b891fb9606287ddace2.jpg)

![](images/086a5e597ca286d0e8d6d3c57db771ecda38fb287615a8c41e69acc71e926746.jpg)  
Figure 5: Training dynamics of co-adaptation strength (CA) and reconstruction quality (PSNR) across different LLFF scenes. CA score (left axis) and PSNR (right axis) over training iterations for DNGaussian and Binocular3DGS on the “flower” and “orchids” scenes of the LLFF dataset.

of commonly visible pixels, and $\begin{array} { r } { \alpha _ { u } ^ { ( k ) } = \sum _ { i \in \mathcal { N } _ { u } ^ { ( k ) } } \alpha _ { i } \prod _ { j = 1 } ^ { i - 1 } ( 1 - \alpha _ { j } ) } \end{array}$ is the accumulated alpha via front-to-back compositing. $\mathcal { N } _ { u } ^ { ( k ) }$ represents the ordered list of Gaussians contributing to pixel $u$ in the $k$ -th rendering, sorted by depth and blended using front-to-back alpha compositing. A higher $\operatorname { C A } ( v )$ score reflects stronger co-adaptation, as the rendered appearance becomes more sensitive to which Gaussians are selected. We further provide a theoretical derivation in the appendix, showing that $\operatorname { C A } ( v )$ directly reflects the coupling between the color and opacity attributes of Gaussians.

Empirical observations on Co-Adaptation score (CA) in sparse-view 3DGS. We summarize three empirical phenomena observed during sparse-view 3DGS training:

1) Increased training views reduce co-adaptation. Figure 4 shows that co-adaptation scores drop consistently as the number of training views increases, for both DNGaussian [2] and Binocular3DGS [10]. While DNGaussian uses random initialization with a relatively stable Gaussian count in LLFF scenes [47], Binocular3DGS leverages a pre-trained keypoint matcher [48] to generate denser initializations with more views. Despite these differences, both methods demonstrate that increasing view counts weakens co-adaptation and improves generalization.   
2) Co-adaptation temporarily weakens during early training. Figure 5 shows the evolution of co-adaptation scores during training. We analyze both DNGaussian and Binocular3DGS on two LLFF scenes, tracking CA scores on training and novel test views. In the early stages—typically the first few thousand iterations—CA scores drop sharply as the model rapidly fits visible content. Afterwards, scores stabilize and oscillate within a fixed range. Notably, Binocular3DGS shows a secondary increase in co-adaptation after 20k iterations, coinciding with the introduction of warpbased supervision on novel views. This supervision likely introduces geometric mismatches, reinforcing undesired dependencies among Gaussians and causing the observed rise in CA.   
3) Co-adaptation is lower at input views than novel views. Across nearly all scenes and training iterations (see Figure 5), co-adaptation scores at input (training) views remain consistently lower than those at novel (test) views. This indicates that co-adaptation is more easily suppressed under familiar viewpoints, while novel views tend to retain stronger entanglements among Gaussians.

Inspired by these empirical findings, we investigate whether suppressing co-adaptation in 3DGS can enhance rendering quality for novel views.

# 3.3 Strategies for Alleviating Co-Adaptation

We explore two regularization strategies to mitigate excessive co-adaptation in 3D Gaussian Splatting. First, we adapt dropout [33, 49] to randomly mask subsets of Gaussians during rendering, reducing over-reliance on fixed combinations. Second, inspired by noise-based regularization [50], we inject Gaussian noise into opacity parameters, encouraging more flexible Gaussian contributions. Both techniques aim to enhance generalization by loosening overly rigid dependencies between Gaussians.

Dropout Regularization. Dropout is a classical regularization technique that mitigates neural network overfitting by randomly disabling a subset of model components during training. Inspired by this idea, we apply a random dropout strategy to the Gaussian set during 3DGS training. At each iteration, every Gaussian has a probability $p$ of being temporarily dropped:

$$
\mathcal {G} _ {\text {t r a i n}} = \left\{g \in \mathcal {G} \mid z _ {g} = 1 \right\}, \quad z _ {g} \sim \operatorname {B e r n o u l l i} (1 - p) \tag {4}
$$

where $\mathcal { G }$ denotes the full set of Gaussians, and $z _ { g }$ is a binary random variable indicating whether Gaussian $g$ is retained $( z _ { g } = 1 )$ ) or dropped $( z _ { g } = 0$ ) during training. Each $z _ { g }$ is independently sampled from a Bernoulli distribution with retention probability $1 - p$ . The rendered image using the surviving subset $\mathcal { G } _ { \mathrm { t r a i n } }$ is then supervised against the ground truth of the corresponding training view. At test time, all Gaussians are used, but we scale their opacities to match training-time expectations:

$$
\alpha_ {g} ^ {\text {t e s t}} = (1 - p) \cdot \alpha_ {g} ^ {\text {t r a i n}}, \quad \forall g \in \mathcal {G}. \tag {5}
$$

Opacity Noise Injection. Besides dropout, we explore injecting stochastic noise into Gaussian opacity to reduce co-adaptation. Unlike dropout, which removes entire Gaussians, opacity noise slightly perturbs each Gaussian’s contribution, improving robustness to varying blending. We also tested adding noise to different parameters: 3D position noise caused instability and blur; SH coefficient noise had little effect, as SH only affects color, not visibility or Gaussian count per pixel; scale noise also reduced co-adaptation but introduced blur with limited quality improvement.

Our final formulation focuses on opacity:

$$
\text {o p a c i t y} \leftarrow \text {o p a c i t y} \cdot (1 + \epsilon), \quad \epsilon \sim \mathcal {N} (0, \sigma^ {2}). \tag {6}
$$

Discussion. (1) Dropout mechanism forces each ray to remain accurately supervised even when part of its contributing Gaussians are randomly omitted. As a result, the model learns to avoid over-reliance on fixed Gaussian configurations, as nearby Gaussians along the ray tend to acquire similar color and opacity characteristics, making them mutually substitutable. Therefore, dropout effectively alleviates excessive co-adaptation in Gaussian Splatting. Furthermore, since some Gaussians may be randomly dropped during training, the remaining ones tend to grow larger to maintain consistent surface coverage. This encourages the model to represent the scene using larger Gaussians, which helps reduce geometric inconsistencies and surface gaps, especially in sparse-view settings. By disrupting such entanglements, dropout enhances both appearance and structural generalization. (2) Opacity noise encourages nearby Gaussians along a ray to exhibit consistent color and transparency characteristics, making them less dependent on specific groupings. By weakening such over-specialized configurations, this strategy improves generalization under sparse-view conditions.

# 4 Experiments

# 4.1 Experiments Setup

Datasets. We conduct experiments on three datasets: LLFF [47], DTU [51], and Blender dataset [52]. Following prior works [10, 53, 54, 55], we use 3 training views for LLFF and DTU, and 8 views for Blender. Test views follow prior settings [10, 53, 54, 55]. Input images are downsampled by a factor of 8 for LLFF, 4 for DTU, and 2 for Blender, relative to their original resolutions.

Baselines. We conduct experiments on 3D Gaussian Splatting (3DGS) [1], DNGaussian [2], FSGS [3], CoR-GS [22], and Binocular3DGS [10]. Our two proposed strategies, dropout regularization and opacity noise injection, are applied to each method to evaluate their effectiveness. Ablation studies are primarily conducted on Binocular3DGS. We follow the official implementations for all baselines. On LLFF, our reproduced results for DNGaussian and CoR-GS slightly differ from the reported values. For Blender, DNGaussian uses different training settings for different scenes, while we adopt a unified setup for fair comparison, which leads to lower results. We also re-run Binocular3DGS with

Table 1: Quantitative Comparison on LLFF and DTU Datasets. We evaluate five sparse-view 3DGS-based methods with and without our proposed co-adaptation suppression strategies, dropout regularization and opacity noise injection. We report PSNR, SSIM, LPIPS, and Co-Adaptation scores (CA) on both training and novel views to assess reconstruction quality and co-adaptation reduction.   

<table><tr><td rowspan="2">Method</td><td rowspan="2">Setting</td><td colspan="5">LLFF [47]</td><td colspan="5">DTU [51]</td></tr><tr><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>Train CA ↓</td><td>Test CA ↓</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>Train CA ↓</td><td>Test CA ↓</td></tr><tr><td rowspan="3">3DGS [1]</td><td>baseline</td><td>19.36</td><td>0.651</td><td>0.232</td><td>0.007543</td><td>0.008206</td><td>17.30</td><td>0.824</td><td>0.152</td><td>0.002096</td><td>0.002869</td></tr><tr><td>w/ dropout</td><td>20.20</td><td>0.691</td><td>0.211</td><td>0.001752</td><td>0.002340</td><td>17.75</td><td>0.850</td><td>0.135</td><td>0.000757</td><td>0.002263</td></tr><tr><td>w/ opacity noise</td><td>19.91</td><td>0.676</td><td>0.223</td><td>0.001531</td><td>0.002300</td><td>17.27</td><td>0.839</td><td>0.140</td><td>0.001203</td><td>0.002390</td></tr><tr><td rowspan="3">DNGaussian [2]</td><td>baseline</td><td>18.93</td><td>0.599</td><td>0.295</td><td>0.007234</td><td>0.007645</td><td>18.91</td><td>0.790</td><td>0.176</td><td>0.005113</td><td>0.005744</td></tr><tr><td>w/ dropout</td><td>19.43</td><td>0.623</td><td>0.302</td><td>0.003242</td><td>0.003821</td><td>19.86</td><td>0.828</td><td>0.149</td><td>0.001201</td><td>0.001917</td></tr><tr><td>w/ opacity noise</td><td>19.15</td><td>0.608</td><td>0.294</td><td>0.004507</td><td>0.005071</td><td>19.52</td><td>0.813</td><td>0.153</td><td>0.001901</td><td>0.002641</td></tr><tr><td rowspan="3">FSGS [3]</td><td>baseline</td><td>20.43</td><td>0.682</td><td>0.248</td><td>0.004580</td><td>0.004758</td><td>17.34</td><td>0.818</td><td>0.169</td><td>0.002078</td><td>0.003313</td></tr><tr><td>w/ dropout</td><td>20.82</td><td>0.716</td><td>0.200</td><td>0.001930</td><td>0.002205</td><td>17.86</td><td>0.838</td><td>0.153</td><td>0.001057</td><td>0.002376</td></tr><tr><td>w/ opacity noise</td><td>20.59</td><td>0.706</td><td>0.210</td><td>0.001666</td><td>0.002020</td><td>17.81</td><td>0.834</td><td>0.156</td><td>0.001096</td><td>0.002245</td></tr><tr><td rowspan="3">CoR-GS [22]</td><td>baseline</td><td>20.17</td><td>0.703</td><td>0.202</td><td>0.005025</td><td>0.005159</td><td>19.21</td><td>0.853</td><td>0.119</td><td>0.001090</td><td>0.001199</td></tr><tr><td>w/ dropout</td><td>20.64</td><td>0.712</td><td>0.217</td><td>0.001442</td><td>0.001617</td><td>19.94</td><td>0.868</td><td>0.118</td><td>0.000378</td><td>0.000611</td></tr><tr><td>w/ opacity noise</td><td>20.28</td><td>0.705</td><td>0.202</td><td>0.003731</td><td>0.003867</td><td>19.54</td><td>0.862</td><td>0.115</td><td>0.000558</td><td>0.000814</td></tr><tr><td rowspan="4">Binocular3DGS [10]</td><td>baseline</td><td>21.44</td><td>0.751</td><td>0.168</td><td>0.001845</td><td>0.001951</td><td>20.71</td><td>0.862</td><td>0.111</td><td>0.001399</td><td>0.001579</td></tr><tr><td>w/ dropout</td><td>22.12</td><td>0.777</td><td>0.154</td><td>0.000875</td><td>0.000978</td><td>21.03</td><td>0.875</td><td>0.108</td><td>0.000752</td><td>0.001146</td></tr><tr><td>w/ opacity noise</td><td>22.12</td><td>0.780</td><td>0.155</td><td>0.000660</td><td>0.000762</td><td>20.92</td><td>0.866</td><td>0.107</td><td>0.001346</td><td>0.001548</td></tr><tr><td>w/ both</td><td>22.11</td><td>0.781</td><td>0.157</td><td>0.000673</td><td>0.000762</td><td>21.05</td><td>0.875</td><td>0.109</td><td>0.000736</td><td>0.001143</td></tr></table>

![](images/8e2219126bb4f7d43eb447e9589ec452c7737d119eaf21c8f13408b065d59955.jpg)

![](images/f435c7331ef4fbef6a37ec6fdbe5969fe5bd538087ffedb58780092dfe3cffd4.jpg)  
Figure 6: Visual comparison on the LLFF dataset based on 3DGS and Binocular3DGS. Suppressing co-adaptation reduces color noise and improves scene geometry and detail quality.

white backgrounds to align with other methods. Baseline results in Table 2 are reported as original / reproduced, showing the original paper values and our re-implementation under the unified setup.

Metrics. To evaluate the rendering quality under novel views, we compute standard image quality metrics including average PSNR (peak signal-to-noise ratio), SSIM [56], and LPIPS [57] on each dataset. To assess the impact of different strategies on co-adaptation, we additionally report Co-Adaptation Score (CA) (Section 3.2) computed on both training views and novel test views.

Implementation Details. To ensure consistent scaling when comparing co-adaptation scores, we adjust the drop ratio during CA computation to account for training-time dropout. Specifically, in the absence of dropout in training, CA is measured by randomly discarding $50 \%$ of the contributing Gaussians. When dropout with rate $p$ (e.g., $p = 0 . 2$ ) is used in training, we instead discard $1 - { \frac { 1 - { \bar { p } } } { 2 } }$ (i.e., $60 \%$ ) of the Gaussians during CA computation in test time.

# 4.2 Comparative Analysis of Co-Adaptation Suppression

(1) Analysis of Quantitative Results on Co-Adaptation and Rendering Quality. We evaluate the impact of our proposed dropout and opacity noise strategies across five 3DGS-based methods in sparse-view settings. As shown in Table 1, both strategies effectively reduce the Co-Adaptation Scores (CA) on both training and novel views across LLFF and DTU datasets, confirming their ability to mitigate over co-adaptation. We further observe that dropout generally outperforms opacity noise in improving rendering quality, consistently achieving higher PSNR and lower LPIPS in almost all tested settings. This suggests that dropout not only reduces co-adaptation but also better preserves novel view fidelity than opacity noise. However, applying both strategies together does not lead

Table 2: Quantitative comparison on Blender dataset for 8 input views. We evaluate three sparse-view 3DGS-based methods with and without our proposed co-adaptation suppression strategies.   

<table><tr><td>Method</td><td>Setting</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>Train CA ↓</td><td>Test CA ↓</td></tr><tr><td rowspan="3">3DGS [1]</td><td>baseline</td><td>23.54</td><td>0.881</td><td>0.095</td><td>0.004247</td><td>0.003937</td></tr><tr><td>w/ dropout</td><td>24.14</td><td>0.890</td><td>0.090</td><td>0.001805</td><td>0.002015</td></tr><tr><td>w/ opacity noise</td><td>23.65</td><td>0.884</td><td>0.094</td><td>0.003167</td><td>0.003136</td></tr><tr><td rowspan="3">DNGaussian [2]</td><td>baseline</td><td>24.31 / 23.41</td><td>0.886 / 0.879</td><td>0.088 / 0.097</td><td>0.004352</td><td>0.004947</td></tr><tr><td>w/ dropout</td><td>23.98</td><td>0.890</td><td>0.089</td><td>0.001973</td><td>0.002585</td></tr><tr><td>w/ opacity noise</td><td>23.43</td><td>0.878</td><td>0.097</td><td>0.004282</td><td>0.004922</td></tr><tr><td rowspan="3">Binocular3DGS [10]</td><td>baseline</td><td>24.71 / 23.81</td><td>0.872 / 0.889</td><td>0.101 / 0.093</td><td>0.001776</td><td>0.001981</td></tr><tr><td>w/ dropout</td><td>24.24</td><td>0.894</td><td>0.090</td><td>0.001383</td><td>0.001539</td></tr><tr><td>w/ opacity noise</td><td>24.24</td><td>0.894</td><td>0.092</td><td>0.001038</td><td>0.001179</td></tr></table>

![](images/b95d901a0e65f32f30fe42a52eec44842549b6465b98222187bd43727477a9cd.jpg)  
Figure 7: Visual comparison on DTU and Blender datasets based on 3DGS and Binocular3DGS. Suppressing co-adaptation leads to clearer appearance representation in novel view rendering.

to further improvements beyond using either strategy alone, indicating they address the same issue without additive benefits. Table 2 extends the comparison to the Blender dataset, where experiments are conducted on 3DGS, DNGaussian, and Binocular3DGS. On Blender, both strategies reduce CA, but the 3DGS baseline shows higher training-view CA than novel-view CA, likely due to the ring-shaped object-based scene structure and denser 8-view coverage. Random initialization and lack of geometric constraints in 3DGS may further blur the distinction between training and novel views.

(2) Visual Improvements on Gaussian Point Clouds and Rendering Quality. We further provide visual comparisons on LLFF, DTU, and Blender datasets. Specifically, Figure 6 presents results on the LLFF dataset, while Figure 7 shows side-by-side comparisons on DTU and Blender datasets. These visualizations highlight improvements by our strategies on LLFF, DTU, and Blender, showing reduced artifacts and clearer structures for both 3DGS and Binocular3DGS. As shown in Figure 6, both strategies effectively suppress the colorful speckle artifacts commonly observed in baseline 3DGS renderings, while also improving the spatial coherence of the reconstructed scenes. Compared to baseline 3DGS, Binocular3DGS starts with a denser, keypoint-guided initialization, which already reduces such artifacts. Nevertheless, applying our strategies further improves the rendered results, producing more complete object appearances—for example, clearer flower petals in the flower and orchids scenes, and sharper boundaries in the trex scene. We emphasize that while Binocular3DGS produces fewer visible artifacts, co-adaptation remains an underlying challenge affecting generalization to novel views. Colorful speckles are merely one extreme symptom of this issue. Our strategies consistently reduce these artifacts and improve rendering quality across both baselines. Additionally, Figure 7 demonstrates that these benefits generalize to DTU and Blender datasets. On DTU and Blender, dropout and opacity noise lead to clearer and more stable structures.

# 4.3 Ablation Studies of Regularization Strategies

(1) Training Dynamics Comparison. Figure 8 compares the training dynamics of Binocular3DGS baseline with our Dropout and Opacity Noise Injection strategies on flower and orchids scenes. Both strategies reduce the CA scores of training and testing views, making the dynamics smoother than the baseline. Although the baseline shows a sharp CA increase around $2 0 \mathrm { k }$ iterations due to adding a warp-based photometric loss, the two strategies help suppress this spike, especially on the flower scene where

![](images/e9d55444f5aa6b72b565733f2701dd4c927937ed30964adb4c039035c9a49753.jpg)  
Figure 8: Training dynamics (CA and PSNR) comparison of Baseline and w/ two training strategies.

no significant rise is observed. On the orchids scene,

Table 3: Ablation study on the dropout probability $p$ in Binocular3DGS on the LLFF dataset.   

<table><tr><td>Dropout p</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>Train CA ↓</td><td>Test CA ↓</td></tr><tr><td>0.0 (Baseline)</td><td>21.440</td><td>0.751</td><td>0.168</td><td>0.001845</td><td>0.001951</td></tr><tr><td>0.1</td><td>21.901</td><td>0.768</td><td>0.157</td><td>0.000995</td><td>0.001066</td></tr><tr><td>0.2</td><td>22.123</td><td>0.777</td><td>0.154</td><td>0.000875</td><td>0.000978</td></tr><tr><td>0.3</td><td>22.037</td><td>0.777</td><td>0.156</td><td>0.000848</td><td>0.000951</td></tr><tr><td>0.4</td><td>22.025</td><td>0.775</td><td>0.158</td><td>0.000849</td><td>0.000926</td></tr><tr><td>0.5</td><td>21.927</td><td>0.773</td><td>0.163</td><td>0.000871</td><td>0.000982</td></tr><tr><td>0.6</td><td>21.793</td><td>0.768</td><td>0.170</td><td>0.000848</td><td>0.000978</td></tr></table>

Table 4: Comparison of different rendering strategies for Binocular3DGS trained with dropout probability $p = 0 . 2$ on the LLFF dataset. Baseline: Training and Rendering without dropout. A: Single random dropout rendering. B: Averaging multiple random dropout renderings (five times). C: Using all Gaussians with opacity scaled by $\bar { ( 1 - p ) }$ .   

<table><tr><td>Strategy</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>Train CA ↓</td><td>Test CA ↓</td></tr><tr><td>Baseline</td><td>21.440</td><td>0.751</td><td>0.168</td><td>0.001845</td><td>0.001951</td></tr><tr><td>A</td><td>21.977</td><td>0.769</td><td>0.162</td><td>0.000875</td><td>0.000978</td></tr><tr><td>B</td><td>22.124</td><td>0.776</td><td>0.157</td><td>0.000875</td><td>0.000978</td></tr><tr><td>C</td><td>22.123</td><td>0.777</td><td>0.154</td><td>0.000875</td><td>0.000978</td></tr></table>

only a slight increase remains. In addition, both strategies improve PSNR over the baseline, showing their effectiveness in stabilizing training and enhancing reconstruction quality.

(2) Ablation on Dropout Probability $p$ and Rendering Strategies. Table 3 presents the ablation study on different dropout probabilities $p$ . We observe that setting $p$ to 0.2 achieves the best overall reconstruction quality metrics. Although this setting yields the lowest training-view CA score, the testing-view CA is not minimized, suggesting that CA score is not strictly monotonic with reconstruction quality. Extremely low CA scores do not necessarily guarantee better rendering results once a certain threshold is reached. In addition, we evaluate three rendering strategies under the same dropout-trained model in Table 4. Strategy A applies random dropout at inference with probability $p$ . Strategy B performs multiple stochastic dropout renderings and averages the results. Strategy C scales the opacity of all Gaussians by $( 1 - p )$ and renders the image in a single pass. Our experiments show that Strategy C achieves the best quality-efficiency trade-off with single-pass rendering, while Strategy B performs similarly but is five times slower.

(3) Ablation on Opacity Noise Scale $\sigma$ . Table 5 reports the ablation study on different opacity noise scales $\sigma$ . We observe that $\sigma = 0 . 8$ achieves the best reconstruction quality. Increasing $\sigma$ gradually reduces both training and testing CA scores. However, when $\sigma$ goes below 0.8, the reconstruction quality starts to degrade, despite further reductions in CA. This again confirms that lower CA does not always improve rendering quality beyond a certain point.

Table 5: Ablation study on the noise scale $\sigma$ applied to opacity on the LLFF dataset.   

<table><tr><td>σ (Noise Scale)</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>Train CA ↓</td><td>Test CA ↓</td></tr><tr><td>0.0 (Baseline)</td><td>21.440</td><td>0.751</td><td>0.168</td><td>0.001845</td><td>0.001951</td></tr><tr><td>0.1</td><td>21.647</td><td>0.757</td><td>0.165</td><td>0.001409</td><td>0.001511</td></tr><tr><td>0.2</td><td>21.864</td><td>0.764</td><td>0.161</td><td>0.001126</td><td>0.001239</td></tr><tr><td>0.3</td><td>21.942</td><td>0.769</td><td>0.158</td><td>0.000959</td><td>0.001074</td></tr><tr><td>0.4</td><td>22.065</td><td>0.774</td><td>0.155</td><td>0.000859</td><td>0.000964</td></tr><tr><td>0.5</td><td>22.072</td><td>0.776</td><td>0.154</td><td>0.000861</td><td>0.000968</td></tr><tr><td>0.6</td><td>21.999</td><td>0.777</td><td>0.155</td><td>0.000794</td><td>0.000895</td></tr><tr><td>0.7</td><td>22.076</td><td>0.777</td><td>0.155</td><td>0.000712</td><td>0.000798</td></tr><tr><td>0.8</td><td>22.119</td><td>0.780</td><td>0.155</td><td>0.000660</td><td>0.000762</td></tr><tr><td>0.9</td><td>22.059</td><td>0.779</td><td>0.157</td><td>0.000589</td><td>0.000693</td></tr><tr><td>1.0</td><td>22.053</td><td>0.779</td><td>0.159</td><td>0.000560</td><td>0.000640</td></tr></table>

# 5 Conclusion

In this paper, we introduce the concept of co-adaptation in 3D Gaussian Splatting (3DGS) [1] and reveal its link to appearance artifacts under sparse-view settings. We propose the Co-Adaptation Score (CA) metric to quantify this effect and show that higher view density naturally reduces co-adaptation. Motivated by this, we propose two simple strategies—dropout regularization and opacity noise injection—that effectively mitigate co-adaptation and improve sparse-view novel view synthesis. We hope our findings inspire future work on mitigating co-adaptation in learned 3D representations.

# References

[1] Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, and George Drettakis. 3d gaussian splatting for real-time radiance field rendering. ACM Trans. Graph., 42(4):139–1, 2023. 1, 2, 3, 6, 7, 8, 9, 15, 19   
[2] Jiahe Li, Jiawei Zhang, Xiao Bai, Jin Zheng, Xin Ning, Jun Zhou, and Lin Gu. Dngaussian: Optimizing sparse-view 3d gaussian radiance fields with global-local depth normalization. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 20775–20785, 2024. 1, 2, 5, 6, 7, 8, 21, 22   
[3] Zehao Zhu, Zhiwen Fan, Yifan Jiang, and Zhangyang Wang. Fsgs: Real-time few-shot view synthesis using gaussian splatting. In European conference on computer vision, pages 145–163. Springer, 2024. 1, 2, 6, 7   
[4] Haofei Xu, Songyou Peng, Fangjinhua Wang, Hermann Blum, Daniel Barath, Andreas Geiger, and Marc Pollefeys. Depthsplat: Connecting gaussian splatting and depth. arXiv preprint arXiv:2410.13862, 2024. 1, 2, 3   
[5] Haolin Xiong. SparseGS: Real-time $3 6 0 ^ { \circ }$ sparse view synthesis using Gaussian splatting. University of California, Los Angeles, 2024. 1, 3   
[6] Chuanrui Zhang, Yingshuang Zou, Zhuoling Li, Minmin Yi, and Haoqian Wang. Transplat: Generalizable 3d gaussian splatting from sparse multi-view images with transformers. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 39, pages 9869–9877, 2025. 1, 3   
[7] Avinash Paliwal, Wei Ye, Jinhui Xiong, Dmytro Kotovenko, Rakesh Ranjan, Vikas Chandra, and Nima Khademi Kalantari. Coherentgs: Sparse novel view synthesis with coherent 3d gaussians. In European Conference on Computer Vision, pages 19–37. Springer, 2024. 1, 3   
[8] Yulong Zheng, Zicheng Jiang, Shengfeng He, Yandu Sun, Junyu Dong, Huaidong Zhang, and Yong Du. Nexusgs: Sparse view synthesis with epipolar depth priors in 3d gaussian splatting. arXiv preprint arXiv:2503.18794, 2025. 1, 3   
[9] Jaeyoung Chung, Jeongtaek Oh, and Kyoung Mu Lee. Depth-regularized optimization for 3d gaussian splatting in few-shot images. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 811–820, 2024. 1, 3   
[10] Liang Han, Junsheng Zhou, Yu-Shen Liu, and Zhizhong Han. Binocular-guided 3d gaussian splatting with view consistency for sparse view synthesis. In The Thirty-eighth Annual Conference on Neural Information Processing Systems. 1, 3, 5, 6, 7, 8, 17, 19, 20   
[11] Shuzhe Wang, Vincent Leroy, Yohann Cabon, Boris Chidlovskii, and Jerome Revaud. Dust3r: Geometric 3d vision made easy. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 20697–20709, 2024. 1   
[12] Zhiwen Fan, Wenyan Cong, Kairun Wen, Kevin Wang, Jian Zhang, Xinghao Ding, Danfei Xu, Boris Ivanovic, Marco Pavone, Georgios Pavlakos, et al. Instantsplat: Unbounded sparse-view pose-free gaussian splatting in 40 seconds. arXiv preprint arXiv:2403.20309, 2(3):4, 2024. 1   
[13] Reiner Birkl, Diana Wofk, and Matthias Müller. Midas v3. 1–a model zoo for robust monocular relative depth estimation. arXiv preprint arXiv:2307.14460, 2023. 3   
[14] Lihe Yang, Bingyi Kang, Zilong Huang, Xiaogang Xu, Jiashi Feng, and Hengshuang Zhao. Depth anything: Unleashing the power of large-scale unlabeled data. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 10371–10381, 2024. 3   
[15] Xi Liu, Chaoyi Zhou, and Siyu Huang. 3dgs-enhancer: Enhancing unbounded 3d gaussian splatting with view-consistent 2d diffusion priors. Advances in Neural Information Processing Systems, 37:133305–133327, 2024. 3

[16] Jay Zhangjie Wu, Yuxuan Zhang, Haithem Turki, Xuanchi Ren, Jun Gao, Mike Zheng Shou, Sanja Fidler, Zan Gojcic, and Huan Ling. Difix $^ { 3 \mathrm { d } + }$ : Improving 3d reconstructions with single-step diffusion models. arXiv preprint arXiv:2503.01774, 2025. 3   
[17] Yingji Zhong, Zhihao Li, Dave Zhenyu Chen, Lanqing Hong, and Dan Xu. Taming video diffusion prior with scene-grounding guidance for 3d gaussian splatting from sparse inputs. arXiv preprint arXiv:2503.05082, 2025. 3   
[18] Wangbo Yu, Jinbo Xing, Li Yuan, Wenbo Hu, Xiaoyu Li, Zhipeng Huang, Xiangjun Gao, Tien-Tsin Wong, Ying Shan, and Yonghong Tian. Viewcrafter: Taming video diffusion models for high-fidelity novel view synthesis. arXiv preprint arXiv:2409.02048, 2024. 3   
[19] Fangfu Liu, Wenqiang Sun, Hanyang Wang, Yikai Wang, Haowen Sun, Junliang Ye, Jun Zhang, and Yueqi Duan. Reconx: Reconstruct any scene from sparse views with video diffusion model. arXiv preprint arXiv:2408.16767, 2024. 3   
[20] Wenqiang Sun, Shuo Chen, Fangfu Liu, Zilong Chen, Yueqi Duan, Jun Zhang, and Yikai Wang. Dimensionx: Create any 3d and 4d scenes from a single image with controllable video diffusion. arXiv preprint arXiv:2411.04928, 2024. 3   
[21] Ruiqi Gao, Aleksander Holynski, Philipp Henzler, Arthur Brussee, Ricardo Martin-Brualla, Pratul Srinivasan, Jonathan T Barron, and Ben Poole. Cat3d: Create anything in 3d with multi-view diffusion models. arXiv preprint arXiv:2405.10314, 2024. 3   
[22] Jiawei Zhang, Jiahe Li, Xiaohan Yu, Lei Huang, Lin Gu, Jin Zheng, and Xiao Bai. Cor-gs: sparse-view 3d gaussian splatting via co-regularization. In European Conference on Computer Vision, pages 335–352. Springer, 2024. 3, 6, 7   
[23] Lukas Radl, Michael Steiner, Mathias Parger, Alexander Weinrauch, Bernhard Kerbl, and Markus Steinberger. Stopthepop: Sorted gaussian splatting for view-consistent real-time rendering. ACM Transactions on Graphics (TOG), 43(4):1–17, 2024. 3   
[24] David Charatan, Sizhe Lester Li, Andrea Tagliasacchi, and Vincent Sitzmann. pixelsplat: 3d gaussian splats from image pairs for scalable generalizable 3d reconstruction. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 19457–19467, 2024. 3   
[25] Yuedong Chen, Haofei Xu, Chuanxia Zheng, Bohan Zhuang, Marc Pollefeys, Andreas Geiger, Tat-Jen Cham, and Jianfei Cai. Mvsplat: Efficient 3d gaussian splatting from sparse multi-view images. In European Conference on Computer Vision, pages 370–386. Springer, 2024. 3   
[26] Yuedong Chen, Chuanxia Zheng, Haofei Xu, Bohan Zhuang, Andrea Vedaldi, Tat-Jen Cham, and Jianfei Cai. Mvsplat360: Feed-forward 360 scene synthesis from sparse views. arXiv preprint arXiv:2411.04924, 2024. 3   
[27] Botao Ye, Sifei Liu, Haofei Xu, Xueting Li, Marc Pollefeys, Ming-Hsuan Yang, and Songyou Peng. No pose, no problem: Surprisingly simple 3d gaussian splats from sparse unposed images. arXiv preprint arXiv:2410.24207, 2024. 3   
[28] Kangjie Chen, BingQuan Dai, Minghan Qin, Dongbin Zhang, Peihao Li, Yingshuang Zou, and Haoqian Wang. Slgaussian: Fast language gaussian splatting in sparse views. arXiv preprint arXiv:2412.08331, 2024. 3   
[29] Shangzhan Zhang, Jianyuan Wang, Yinghao Xu, Nan Xue, Christian Rupprecht, Xiaowei Zhou, Yujun Shen, and Gordon Wetzstein. Flare: Feed-forward geometry, appearance and camera estimation from uncalibrated sparse views. arXiv preprint arXiv:2502.12138, 2025. 3   
[30] Chen Ziwen, Hao Tan, Kai Zhang, Sai Bi, Fujun Luan, Yicong Hong, Li Fuxin, and Zexiang Xu. Long-lrm: Long-sequence large reconstruction model for wide-coverage gaussian splats. arXiv preprint arXiv:2410.12781, 2024. 3   
[31] Yexing Xu, Longguang Wang, Minglin Chen, Sheng Ao, Li Li, and Yulan Guo. Dropoutgs: Dropping out gaussians for better sparse-view rendering. arXiv preprint arXiv:2504.09491, 2025. 3

[32] Hyunwoo Park, Gun Ryu, and Wonjun Kim. Dropgaussian: Structural regularization for sparse-view gaussian splatting. arXiv preprint arXiv:2504.00773, 2025. 3   
[33] Geoffrey E Hinton, Nitish Srivastava, Alex Krizhevsky, Ilya Sutskever, and Ruslan R Salakhutdinov. Improving neural networks by preventing co-adaptation of feature detectors. arXiv preprint arXiv:1207.0580, 2012. 3, 6   
[34] Li Wan, Matthew Zeiler, Sixin Zhang, Yann Le Cun, and Rob Fergus. Regularization of neural networks using dropconnect. In International conference on machine learning, pages 1058–1066. PMLR, 2013. 3   
[35] Xavier Gastaldi. Shake-shake regularization. arXiv preprint arXiv:1705.07485, 2017. 3   
[36] Gao Huang, Yu Sun, Zhuang Liu, Daniel Sedra, and Kilian Q Weinberger. Deep networks with stochastic depth. In Computer Vision–ECCV 2016: 14th European Conference, Amsterdam, The Netherlands, October 11–14, 2016, Proceedings, Part IV 14, pages 646–661. Springer, 2016. 3   
[37] David Krueger, Tegan Maharaj, János Kramár, Mohammad Pezeshki, Nicolas Ballas, Nan Rosemary Ke, Anirudh Goyal, Yoshua Bengio, Aaron Courville, and Chris Pal. Zoneout: Regularizing rnns by randomly preserving hidden activations. arXiv preprint arXiv:1606.01305, 2016. 3   
[38] Lijun Wu, Juntao Li, Yue Wang, Qi Meng, Tao Qin, Wei Chen, Min Zhang, Tie-Yan Liu, et al. R-drop: Regularized dropout for neural networks. Advances in neural information processing systems, 34:10890–10905, 2021. 3   
[39] Vikas Verma, Alex Lamb, Christopher Beckham, Amir Najafi, Ioannis Mitliagkas, David Lopez-Paz, and Yoshua Bengio. Manifold mixup: Better representations by interpolating hidden states. In International conference on machine learning, pages 6438–6447. PMLR, 2019. 3   
[40] Dan Hendrycks, Norman Mu, Ekin D Cubuk, Barret Zoph, Justin Gilmer, and Balaji Lakshminarayanan. Augmix: A simple data processing method to improve robustness and uncertainty. arXiv preprint arXiv:1912.02781, 2019. 3   
[41] Pierre Baldi and Peter J Sadowski. Understanding dropout. Advances in neural information processing systems, 26, 2013. 3   
[42] Roman Novak, Yasaman Bahri, Daniel A Abolafia, Jeffrey Pennington, and Jascha Sohl-Dickstein. Sensitivity and generalization in neural networks: an empirical study. arXiv preprint arXiv:1802.08760, 2018. 3   
[43] Yarin Gal and Zoubin Ghahramani. Dropout as a bayesian approximation: Representing model uncertainty in deep learning. In international conference on machine learning, pages 1050–1059. PMLR, 2016. 3   
[44] Markus Gross and Hanspeter Pfister. Point-based graphics. Elsevier, 2011. 3   
[45] Arie Kaufman, Daniel Cohen, and Roni Yagel. Volume graphics. Computer, 26(7):51–64, 1993. 3   
[46] William E Lorensen and Harvey E Cline. Marching cubes: A high resolution 3d surface construction algorithm. In Seminal graphics: pioneering efforts that shaped the field, pages 347–353. 1998. 3   
[47] Ben Mildenhall, Pratul P Srinivasan, Rodrigo Ortiz-Cayon, Nima Khademi Kalantari, Ravi Ramamoorthi, Ren Ng, and Abhishek Kar. Local light field fusion: Practical view synthesis with prescriptive sampling guidelines. ACM Transactions on Graphics (ToG), 38(4):1–14, 2019. 5, 6, 7, 15   
[48] Prune Truong, Martin Danelljan, Radu Timofte, and Luc Van Gool. Pdc-net+: Enhanced probabilistic dense correspondence network. IEEE Transactions on Pattern Analysis and Machine Intelligence, 45(8):10247–10266, 2023. 5

[49] Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever, and Ruslan Salakhutdinov. Dropout: a simple way to prevent neural networks from overfitting. The journal of machine learning research, 15(1):1929–1958, 2014. 6   
[50] Chris M Bishop. Training with noise is equivalent to tikhonov regularization. Neural computation, 7(1):108–116, 1995. 6   
[51] Rasmus Jensen, Anders Dahl, George Vogiatzis, Engin Tola, and Henrik Aanæs. Large scale multi-view stereopsis evaluation. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 406–413, 2014. 6, 7, 15   
[52] Ben Mildenhall, Pratul P Srinivasan, Matthew Tancik, Jonathan T Barron, Ravi Ramamoorthi, and Ren Ng. Nerf: Representing scenes as neural radiance fields for view synthesis. Communications of the ACM, 65(1):99–106, 2021. 6, 15   
[53] Michael Niemeyer, Jonathan T Barron, Ben Mildenhall, Mehdi SM Sajjadi, Andreas Geiger, and Noha Radwan. Regnerf: Regularizing neural radiance fields for view synthesis from sparse inputs. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 5480–5490, 2022. 6   
[54] Jiawei Yang, Marco Pavone, and Yue Wang. Freenerf: Improving few-shot neural rendering with free frequency regularization. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 8254–8263, 2023. 6   
[55] Ajay Jain, Matthew Tancik, and Pieter Abbeel. Putting nerf on a diet: Semantically consistent few-shot view synthesis. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 5885–5894, 2021. 6   
[56] Zhou Wang, Alan C Bovik, Hamid R Sheikh, and Eero P Simoncelli. Image quality assessment: from error visibility to structural similarity. IEEE transactions on image processing, 13(4): 600–612, 2004. 7, 17   
[57] Richard Zhang, Phillip Isola, Alexei A Efros, Eli Shechtman, and Oliver Wang. The unreasonable effectiveness of deep features as a perceptual metric. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 586–595, 2018. 7, 17   
[58] Zongxin Ye, Wenyu Li, Sidun Liu, Peng Qiao, and Yong Dou. Absgs: Recovering fine details in 3d gaussian splatting. In Proceedings of the 32nd ACM International Conference on Multimedia, pages 1053–1061, 2024. 20   
[59] Yarin Gal, Jiri Hron, and Alex Kendall. Concrete dropout. Advances in neural information processing systems, 30, 2017. 21   
[60] Xiaobiao Du, Yida Wang, and Xin Yu. Mvgs: Multi-view-regulated gaussian splatting for novel view synthesis. arXiv preprint arXiv:2410.02103, 2024. 22

# A Appendix / Supplemental Material

# A.1 Theoretical Analysis of Co-Adaptation Score

Note. In the main paper, CA is reported as the average pixel-wise variance over the commonly visible region of an entire image. Here, for clarity, we derive the formula for a single pixel $u$ .

We begin by formalizing how random dropout perturbs the rendered color. Under a dropout mask $\mathbf { z } = ( z _ { 1 } , \ldots , z _ { n } ) \mathrm { . }$ —where each $z _ { i } \in \{ 0 , 1 \}$ independently indicates whether Gaussian $i$ is kept—the color at pixel $u$ is

$$
C ^ {(\mathbf {z})} (u) = \sum_ {i \in \mathcal {N} (u)} z _ {i} c _ {i} \alpha_ {i} \prod_ {j <   i} \left(1 - z _ {j} \alpha_ {j}\right). \tag {7}
$$

Here $\mathcal { N } ( u )$ is the depth-sorted list of Gaussians projecting to pixel u, $c _ { i }$ and $\alpha _ { i }$ are the color and opacity of Gaussian $i$ , and the product term is the usual front-to-back transmittance. The Co-Adaptation Score measures how much $C ^ { ( \mathbf { z } ) } ( u )$ fluctuates as we sample different masks:

$$
\operatorname {C A} (u) = \operatorname {V a r} _ {\mathbf {z}} \left(C ^ {(\mathbf {z})} (u)\right). \tag {8}
$$

A large variance indicates that dropping a subset of Gaussians greatly alters the pixel color, i.e. that Gaussians have become overly co-dependent. To see how CA depends on the individual parameters, we apply a first-order expansion of the transmittance:

$$
\prod_ {j <   i} \left(1 - z _ {j} \alpha_ {j}\right) \approx 1 - \sum_ {j <   i} z _ {j} \alpha_ {j}. \tag {9}
$$

Substituting back and discarding second-order (and higher) interactions yields

$$
C ^ {(\mathbf {z})} (u) \approx \sum_ {i} z _ {i} c _ {i} \alpha_ {i} - \sum_ {i} z _ {i} c _ {i} \alpha_ {i} \sum_ {j <   i} z _ {j} \alpha_ {j}. \tag {10}
$$

In this approximation, the dominant term is the simple sum of active contributions. Neglecting the smaller second term, the variance becomes

$$
\operatorname {C A} (u) \approx \operatorname {V a r} _ {\mathbf {z}} \left(\sum_ {i} z _ {i} c _ {i} \alpha_ {i}\right). \tag {11}
$$

Since each $z _ { i }$ is a Bernoulli random variable with success probability $\operatorname* { P r } [ z _ { i } = 1 ] = 1 - p$ , where $p$ denotes the dropout probability, its first and second moments are given by

$$
\mathbb {E} \left[ z _ {i} \right] = 1 - p, \quad \operatorname {V a r} \left(z _ {i}\right) = p (1 - p). \tag {12}
$$

As the dropout decisions $z _ { i }$ are independent across different Gaussians, we can derive the variance of the total weighted sum of Gaussian contributions to pixel $u$ as follows:

$$
\operatorname {V a r} \left(\sum_ {i} z _ {i} c _ {i} \alpha_ {i}\right) = \sum_ {i} \operatorname {V a r} \left(z _ {i}\right) \left(c _ {i} \alpha_ {i}\right) ^ {2} = p (1 - p) \sum_ {i} \left(c _ {i} \alpha_ {i}\right) ^ {2}. \tag {13}
$$

Hence, we obtain a simplified expression for the Co-Adaptation Score (CA) at pixel u:

$$
\operatorname {C A} (u) \approx p (1 - p) \sum_ {i \in \mathcal {N} (u)} \left(c _ {i} \alpha_ {i}\right) ^ {2}. \tag {14}
$$

This final form shows that the CA score grows proportionally with the sum of squared weighted color-opacity terms across all Gaussians contributing to pixel $u$ , scaled by the dropout-related variance factor $p ( 1 - p )$ . It quantitatively captures how variations in both color and opacity among Gaussians manifest as co-adaptation under random dropout perturbations.

Equation 14 highlights several key insights: (1) Dependence on opacity and color: Gaussians with large $c _ { i } \alpha _ { i }$ terms contribute more significantly to the CA score. When these contributions are similar or redundant, the resulting variance—and thus co-adaptation—is low. (2) Effect of dropout rate: The multiplicative factor $p ( 1 - p )$ reaches its maximum at $p = 0 . 5$ , justifying our choice to adopt this value in practice to enhance the sensitivity of the CA metric. (3) Regularization implications: Perturbations to $c _ { i } \alpha _ { i }$ (e.g., via noise injection or dropout) reduce the magnitudes of the summation terms, leading to lower CA scores and implicitly mitigating excessive interdependence among Gaussians.

In summary, this theoretical analysis substantiates the CA score as a principled indicator of coloropacity coupling strength under dropout perturbations, thereby providing a foundation for the design of our co-adaptation suppression strategies.

![](images/7221aa5538b4e8c7248f10d8857e39337ab8f28cc05e040001f60f04435c7c93.jpg)

![](images/def495eb9897f5ed7c48595bbf5bed22fa0f1a861c2ddc7aa7c76a2b6d2f51b3.jpg)  
Figure 9: Visual comparison on the LLFF dataset based on 3DGS. Suppressing co-adaptation reduces color noise (see the changes in the GS point cloud) and improves scene geometry and detail quality.   
Figure 10: Visual comparison on the DTU dataset based on 3DGS. Suppressing co-adaptation leads to more consistent scene fusion across views, resulting in clearer structure and more accurate details.

# A.2 Extended Qualitative Results

We present additional qualitative results on the LLFF [47], DTU [51], and Blender [52] datasets to further illustrate the visual improvements brought by our co-adaptation suppression strategies.

LLFF. We first examine the LLFF dataset, where improvements are clearly observed both in rendered images and Gaussian point clouds. As shown in Figure 9, our methods yield point clouds that are cleaner and more geometrically coherent. The baseline 3D Gaussian Splatting (3DGS) [1] often produces scattered, colorful speckles, which are significantly suppressed after applying our coadaptation regularization. These visual improvements in point clouds directly lead to better rendering in novel views. For instance, in the trex scene, fossil bones exhibit high-frequency flickering and speckling in the baseline, which are clearly alleviated with our methods. In the flower scene, petals and leaves display incorrect colorization under novel views, while the regularized versions better preserve the natural appearance. Similarly, in the fern scene, severe color inconsistencies appear on the pole, ground, and leaf textures under the baseline, but these are significantly reduced when co-adaptation is suppressed. Overall, the results suggest that reducing co-adaptation enhances both structural consistency and appearance fidelity in sparse-view 3DGS.

DTU. On the DTU dataset, we observe that both co-adaptation suppression strategies significantly enhance structural coherence and reduce visual artifacts in sparse-view 3DGS. As illustrated in

![](images/561371520decacb15ab3f9604d64630791a26ce4f95ce978a3f3fd3e0be425b2.jpg)  
Figure 11: Visual comparison on the Blender dataset based on 3DGS. Suppressing co-adaptation reduces floating artifacts and enhances the completeness and clarity of fine structures.

![](images/9f61fffc64ed5e4f31267e9363fd7500d17e1e693725ec3a6f4c7ccb11c52e8b.jpg)  
Figure 12: Visual comparison on LLFF dataset across multiple methods, using Binocular3DGS as the baseline. Suppressing co-adaptation further reduces colorful speckle artifacts and floating noise, while enhancing the completeness and structural coherence of the reconstructed geometry.

Figure 10, suppressing co-adaptation leads to improved fusion across views, enabling more accurate and consistent detail reconstruction. In the scene containing multiple stacked boxes, our methods help preserve fine-scale textual details on the box surfaces, with the characters on the packaging appearing noticeably clearer compared to the baseline. In the scene with the red ball, our regularization strategies substantially reduce the bright floating speckles that frequently appear in front of the camera, especially near the lens center, leading to a cleaner and more complete object reconstruction. Furthermore, in the scene featuring a small pink pig plush toy, the eyes of the pig—barely visible in the baseline—are successfully reconstructed under novel views when using either of our suppression methods. These improvements confirm that controlling co-adaptation strengthens the model’s ability to render fine geometric and appearance details in complex real-world scenes.

Blender. On the Blender dataset, we observe consistent improvements in rendering quality and structural fidelity when applying co-adaptation suppression strategies. As shown in Figure 11, both dropout and opacity noise help reduce subtle artifacts and enhance reconstruction realism under sparseview supervision. In the chair and drums scenes, novel view renderings generated with our methods

Table 6: Ablation study on the noise scale $\sigma$ applied to scale parameters in Binocular3DGS on the LLFF dataset. We use multiplicative noise with different $\sigma$ values and evaluate the impact on rendering quality and co-adaptation.   

<table><tr><td>Scale Noise σ</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>Train CA ↓</td><td>Test CA ↓</td></tr><tr><td>0.0 (Baseline)</td><td>21.440</td><td>0.751</td><td>0.168</td><td>0.001845</td><td>0.001951</td></tr><tr><td>0.1</td><td>21.551</td><td>0.755</td><td>0.166</td><td>0.001520</td><td>0.001682</td></tr><tr><td>0.2</td><td>21.760</td><td>0.760</td><td>0.161</td><td>0.001326</td><td>0.001432</td></tr><tr><td>0.3</td><td>21.724</td><td>0.762</td><td>0.161</td><td>0.001148</td><td>0.001238</td></tr><tr><td>0.4</td><td>21.690</td><td>0.762</td><td>0.161</td><td>0.001075</td><td>0.001237</td></tr><tr><td>0.5</td><td>21.674</td><td>0.765</td><td>0.159</td><td>0.001009</td><td>0.001091</td></tr><tr><td>0.6</td><td>21.685</td><td>0.766</td><td>0.159</td><td>0.000927</td><td>0.001014</td></tr><tr><td>0.7</td><td>21.597</td><td>0.762</td><td>0.162</td><td>0.000945</td><td>0.001012</td></tr></table>

exhibit fewer detail-related artifacts, particularly around fine structures such as chair legs and drum edges, resulting in more accurate geometry and cleaner appearance. In the ficus scene, both strategies significantly improve the photorealism of the reconstructed flowerpot, leading to more consistent shading and geometry that better match the true scene layout. Additionally, in the hotdog scene, we observe a clear reduction in floating speckle artifacts outside the object boundary—especially near the sausage and tray—demonstrating the effectiveness of co-adaptation suppression in eliminating non-semantic visual noise. Together, these results highlight the generalizability of our techniques to synthetic datasets with complex textures and fine-scale geometry.

Method Comparison. Figure 12 presents a visual comparison across multiple 3DGS methods, using Binocular3DGS [10] as the baseline. Binocular3DGS is a strong baseline with geometry-aware initialization, yet our co-adaptation suppression strategies (dropout and opacity noise) still lead to noticeable improvements. In the flower scene, existing sparse-view approaches exhibit occasional color speckles and geometry gaps; applying our methods further reduces these artifacts and yields more complete, coherent novel view reconstructions.

# A.3 Exploration of Noise Injection on Different Gaussian Attributes

Beyond the opacity noise experiments presented in the main paper, we further explore noise injection on other Gaussian parameters, including the scale, position, and SH (spherical harmonics) coefficients. These experiments aim to analyze whether perturbing other parameters can also suppress co-adaptation and improve rendering quality under sparse-view settings.

Scale Noise Injection. We first examine the effect of injecting multiplicative noise into the scale parameters of Gaussians. Similar to opacity noise, we apply multiplicative perturbation as follows:

$$
\tilde {s} = s \cdot (1 + \epsilon), \quad \epsilon \sim \mathcal {N} (0, \sigma^ {2}), \tag {15}
$$

where $s$ denotes the original scale and $\sigma$ is the noise strength. The results of this experiment are summarized in Table 6. Compared to the Binocular3DGS baseline, scale noise yields limited improvements in overall reconstruction metrics such as PSNR, SSIM [56], and LPIPS [57]. However, it reduces the co-adaptation strength (CA) on both training and novel views, indicating that scale perturbation helps decouple Gaussian interactions to some extent. This finding aligns with our visual observations in Figure 13, where scale noise improves scene-level geo-

metric coherence in some cases, but introduces mild local blurring in object details. The observed trade-off can be explained by the functional role of scale in Gaussian rendering: perturbing scale slightly alters the spatial support of Gaussians, which may improve coverage and fusion in sparse-view settings, but risks oversmoothing fine structures. As a result, while scale noise contributes to better scene fusion in some examples, it reduces local detail sharpness, leading to modest overall gains.

Position Noise Injection. For position parameters, we introduce additive noise scaled by the nearestneighbor distance of each Gaussian, which perturbs their spatial locations and disrupts alignment

![](images/e63dfa33e1d69ec23b7e1c7a7a8a5a62d9116a9c5c26605608564cee670c61a9.jpg)

![](images/b49b21272173a3b845ed2c98781ead8d932800bfa04bf861cc577abcb2e49c28.jpg)

![](images/e2912aa7b1b2191107b5061ce744d6d182e86f60e092d452f0c624733e303948.jpg)

![](images/c9a6d33c8a17bce401c087f654f04a5a25f98fa2ed3e15f273b9cd67ecb4b09e.jpg)  
Baseline   
w/ scale noise   
Figure 13: Visual comparison of scale noise effects in Binocular3DGS.

Table 7: Ablation study of position and SH noise injection on the LLFF dataset. Position noise is added as Gaussian noise scaled by nearest-neighbor distance; SH noise is applied multiplicatively.   

<table><tr><td>Noise Scale</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>Train CA ↓</td><td>Test CA ↓</td></tr><tr><td>0.0 (Baseline)</td><td>21.440</td><td>0.751</td><td>0.168</td><td>0.001845</td><td>0.001951</td></tr><tr><td colspan="6">Position Noise (additive)</td></tr><tr><td>0.1</td><td>21.093</td><td>0.742</td><td>0.171</td><td>0.001701</td><td>0.001812</td></tr><tr><td>0.3</td><td>20.760</td><td>0.726</td><td>0.182</td><td>0.001594</td><td>0.001730</td></tr><tr><td>0.5</td><td>20.540</td><td>0.715</td><td>0.189</td><td>0.001653</td><td>0.001733</td></tr><tr><td colspan="6">SH Noise (multiplicative)</td></tr><tr><td>0.1</td><td>21.475</td><td>0.749</td><td>0.171</td><td>0.001769</td><td>0.001876</td></tr><tr><td>0.3</td><td>21.391</td><td>0.750</td><td>0.170</td><td>0.001633</td><td>0.001753</td></tr><tr><td>0.5</td><td>21.390</td><td>0.751</td><td>0.168</td><td>0.001799</td><td>0.001906</td></tr></table>

Table 8: Ablation study on different SH orders used in 3DGS under sparse-view settings on the LLFF dataset. We evaluate rendering quality and co-adaptation across SH0 to SH3.   

<table><tr><td>SH Order</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>Train CA ↓</td><td>Test CA ↓</td></tr><tr><td>0</td><td>19.293</td><td>0.652</td><td>0.235</td><td>0.006736</td><td>0.007259</td></tr><tr><td>1</td><td>19.239</td><td>0.651</td><td>0.234</td><td>0.007087</td><td>0.007587</td></tr><tr><td>2</td><td>19.377</td><td>0.657</td><td>0.229</td><td>0.007167</td><td>0.007858</td></tr><tr><td>3 (Baseline)</td><td>19.357</td><td>0.651</td><td>0.232</td><td>0.007543</td><td>0.008206</td></tr></table>

with the image plane. Even under small perturbations, this leads to degraded convergence and blurred geometry in sparse-view training. Although a coarse-to-fine training strategy can somewhat stabilize optimization, its effect on overall reconstruction quality remains limited.

SH Noise Injection. For SH parameters, we apply multiplicative noise in the form $\tilde { c } = c \cdot ( 1 + \epsilon )$ with $\epsilon \sim \mathcal { N } ( \bar { 0 } , \sigma ^ { 2 } )$ to perturb the directional color components. However, since SH parameters do not affect the spatial configuration of Gaussians along a ray, they do not influence the contribution weights of Gaussians during the alpha blending process. As a result, SH noise has limited effect on alleviating co-adaptation. While it may seem intuitive that perturbing SH and opacity could yield similar regularization effects—since both influence final pixel colors—their impact on rendering differs fundamentally. Opacity noise directly modifies the weight assigned to each Gaussian during alpha blending, thereby altering the effective contribution and even the number of Gaussians used to render a pixel. This enables opacity noise to disrupt the co-adapted structure more substantially. In contrast, SH perturbation only changes the emitted color of each Gaussian without modifying its blending weight, thus providing limited relief against co-adaptation.

# A.4 Extended Ablation on SH Orders

To investigate whether the choice of SH (spherical harmonics) order plays a significant role in co-adaptation, we conduct a controlled ablation study using SH orders from 0 to 3 in vanilla 3DGS training under sparse-view settings. The quantitative results are shown in Table 8, and corresponding qualitative comparisons of Gaussian point clouds are visualized in Figure 14.

![](images/bdb5bbeee9208215f9ceab0a75b829115fdb50b953eac430a3c84047c4ff59a0.jpg)  
Figure 14: Visualization of Gaussian point clouds under different SH orders on the LLFF flower scene. SH0 yields cleaner points, while higher SH orders occasionally introduce more color speckles.

We observe that lower SH orders, especially SH0, tend to yield slightly lower co-adaptation scores and cleaner Gaussian point distributions. In contrast, SH1 to SH3 occasionally produce localized color speckles, but these artifacts appear stochastically—without a consistent correlation to SH order. For example, SH1 may exhibit more noticeable artifacts than SH2 in certain training runs. Overall, the differences in co-adaptation strength across SH0 to SH3 remain relatively minor, and the emergence of appearance artifacts is not strongly determined by the SH order. These findings suggest that while SH complexity may influence directional appearance expressiveness, it is not a dominant factor in controlling co-adaptation or mitigating color artifacts in sparse-view 3DGS.

# A.5 Gaussian Count Comparison

To supplement our main experiments, we provide a detailed comparison of the final average number of Gaussians under different training strategies on the LLFF dataset. Specifically, we compare vanilla 3DGS and Binocular3DGS baselines with our proposed dropout and opacity noise regularization strategies. Results are summarized in Table 9.

Table 9: Final Gaussian count and performance metrics under different strategies on LLFF.   

<table><tr><td>Setting</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>Train CA ↓</td><td>Test CA ↓</td><td>Final GS Count</td></tr><tr><td>3DGS [1]</td><td>19.36</td><td>0.651</td><td>0.232</td><td>0.007543</td><td>0.008206</td><td>111137</td></tr><tr><td>w/ dropout</td><td>20.20</td><td>0.691</td><td>0.211</td><td>0.001752</td><td>0.002340</td><td>115046</td></tr><tr><td>w/ opacity noise</td><td>19.91</td><td>0.676</td><td>0.223</td><td>0.001531</td><td>0.002300</td><td>98356</td></tr><tr><td>Binocular3DGS [10]</td><td>21.44</td><td>0.751</td><td>0.168</td><td>0.001845</td><td>0.001951</td><td>102021</td></tr><tr><td>w/ dropout</td><td>22.12</td><td>0.777</td><td>0.154</td><td>0.000875</td><td>0.000978</td><td>122340</td></tr><tr><td>w/ opacity noise</td><td>22.12</td><td>0.780</td><td>0.155</td><td>0.000660</td><td>0.000762</td><td>104832</td></tr></table>

These results show that our method does not improve the CA-score by duplicating Gaussians. The final Gaussian count remains comparable to, or even lower than, the vanilla baselines. This supports that the improvements in CA metrics reflect genuine regularization effects on opacity and color distributions, rather than a degenerate collapse of the representation space.

# A.6 Exploration of a Color Variance Metric (CV)

To further understand how our proposed dropout and opacity noise strategies influence color distribution, we introduce an auxiliary metric to measure the variance of rendered colors while decoupling it from opacity variations. Specifically, we adopt a pixel-wise color variance formulation that weighs contributing colors $c _ { i }$ using their rendering compositing weights $w _ { i }$ , defined as:

$$
w _ {i} = \alpha_ {i} \cdot \prod_ {j = 1} ^ {i - 1} \left(1 - \alpha_ {j}\right) \tag {16}
$$

We compute the color variance of each pixel using the following formulation:

$$
\operatorname {V a r} (c) = \frac {\sum_ {i} w _ {i} c _ {i} ^ {2}}{\sum_ {i} w _ {i}} - \left(\frac {\sum_ {i} w _ {i} c _ {i}}{\sum_ {i} w _ {i}}\right) ^ {2} \tag {17}
$$

This formulation reflects the variance of color contributions that is decoupled from the opacity aggregation behavior during splatting. Averaging the per-pixel variance over the entire image yields a global color variance metric (CV).

Table 10 reports the CV metric, co-adaptation scores (CA), and final Gaussian statistics under different regularization strategies. The experiments are conducted on the LLFF dataset using both the vanilla 3DGS and Binocular3DGS baseline.

Table 10: Color variance (CV) and co-adaptation score (CA) under different strategies on LLFF.   

<table><tr><td>Setting</td><td>PSNR ↑</td><td>Train CA ↓</td><td>Test CA ↓</td><td>Train CV ↓</td><td>Test CV ↓</td><td>Final GS Count</td><td>GS Radius</td></tr><tr><td>Binocular3DGS [10]</td><td>21.44</td><td>0.001845</td><td>0.001951</td><td>0.2496</td><td>0.2563</td><td>102021</td><td>21.38</td></tr><tr><td>w/ dropout</td><td>22.12</td><td>0.000875</td><td>0.000978</td><td>0.0992</td><td>0.1065</td><td>122340</td><td>35.93</td></tr><tr><td>w/ opacity noise</td><td>22.12</td><td>0.000660</td><td>0.000762</td><td>0.0476</td><td>0.0534</td><td>104832</td><td>31.64</td></tr></table>

We observe that both dropout and opacity noise substantially reduce the proposed CV metric and the CA score. The opacity noise achieves the lowest CV. In contrast, dropout occasionally results in slightly larger Gaussians, which may contribute to a marginally higher CV and CA.

Additionally, we have also experimented with an alternative regularization scheme that explicitly aligns the color directions of Gaussians (after normalization) with the ground truth ray direction. However, this strict constraint significantly degraded rendering quality, likely due to the loss of flexibility in 3D Gaussian expression.

# A.7 Comparison with Alternative Strategies for Reducing Co-Adaptation

To better situate our proposed methods within the broader landscape of appearance artifact mitigation and generalization enhancement in sparse-view 3DGS, we additionally compare with three alternative strategies that are known or expected to influence model co-adaptation behavior. All comparisons are conducted based on the Binocular3DGS baseline and evaluated on the LLFF dataset.

• Baseline w/ Scale Noise: We inject multiplicative noise into the scale parameters of Gaussians during training. This strategy introduces spatial variation and slightly perturbs the scale consistency across views, which can act as a regularizer against overfitting and co-adaptation.   
• Baseline w/ AbsGS [58]: We apply pixel-wise absolute gradient accumulation for Gaussian densification, replacing the standard gradient used in vanilla 3DGS. This method promotes the preservation of fine structures and reduces appearance artifacts, which may help alleviate view-specific co-adaptation.   
• Baseline w/o Opacity Decay [10]: We remove the default multiplicative decay applied to Gaussian opacity parameters $( \times 0 . 9 9 5$ per iteration). Without this decay, redundant Gaussian opacities tend to maintain, causing higher co-adaptation scores, reduced sparsity, and more pronounced floating artifacts.

Table 11 summarizes the comparison results across several quantitative metrics, including rendering quality (PSNR, SSIM, LPIPS) and co-adaptation strength (Train/Test CA).   
Table 11: Comparison of different strategies for mitigating co-adaptation and improving rendering quality on LLFF.   

<table><tr><td>Setting</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>Train CA ↓</td><td>Test CA ↓</td></tr><tr><td>baseline [10]</td><td>21.44</td><td>0.751</td><td>0.168</td><td>0.001845</td><td>0.001951</td></tr><tr><td>w/ dropout</td><td>22.12</td><td>0.777</td><td>0.154</td><td>0.000875</td><td>0.000978</td></tr><tr><td>w/ opacity noise</td><td>22.12</td><td>0.780</td><td>0.155</td><td>0.000660</td><td>0.000762</td></tr><tr><td>w/ scale noise</td><td>21.68</td><td>0.766</td><td>0.159</td><td>0.000927</td><td>0.001014</td></tr><tr><td>w/ AbsGS [58]</td><td>21.61</td><td>0.754</td><td>0.163</td><td>0.001446</td><td>0.001593</td></tr><tr><td>w/o opacity decay [10]</td><td>20.26</td><td>0.708</td><td>0.202</td><td>0.004413</td><td>0.004830</td></tr></table>

We observe that dropout and opacity noise yield the lowest co-adaptation scores and the best rendering metrics overall. Scale noise also helps mitigate co-adaptation to some extent, while AbsGS provides a balance between detail preservation and regularization. In contrast, removing the opacity decay results in a substantial increase in co-adaptation scores and degrades rendering quality.

These results provide empirical evidence that multiple strategies—both architectural and regularization-based—can influence co-adaptation behavior in 3DGS. Our proposed dropout and opacity noise methods remain the most effective among them in reducing co-adaptation.

# A.8 Impact on Geometry Reconstruction

Beyond the improvement in appearance fidelity, we also assess whether our proposed regularization strategies enhance the quality of geometry reconstruction in sparse-view settings. To this end, we compare the predicted depth maps from trained 3DGS models against pseudo ground-truth depth maps gained under an 18-view denser configuration on the LLFF dataset.

We evaluate the quality of depth using the following standard metrics:

• AbsRel: Mean absolute relative error between predicted and reference depths.   
• RMSE: Root mean squared error, capturing the overall deviation.   
• MAE: Mean absolute error, measuring absolute differences in depth.   
• Log10: Logarithmic error, which is more sensitive to errors in distant regions.

Table 12: Depth quality under sparse-view settings (LLFF, 3 views).   

<table><tr><td>Setting</td><td>AbsRel ↓</td><td>RMSE ↓</td><td>MAE ↓</td><td>Log10 ↓</td></tr><tr><td>baseline [2]</td><td>0.0732</td><td>4.2785</td><td>2.5802</td><td>0.0314</td></tr><tr><td>w/ dropout</td><td>0.0676</td><td>4.1048</td><td>2.4258</td><td>0.0295</td></tr><tr><td>w/ opacity noise</td><td>0.0651</td><td>3.9182</td><td>2.2923</td><td>0.0276</td></tr></table>

We observe that both dropout and opacity noise consistently improve geometry prediction quality across all four metrics, with opacity noise showing the strongest impact.

# A.9 Exploration of Advanced Dropout Strategies

To further investigate how to suppress co-adaptation more effectively in sparse-view 3DGS reconstruction, we explore several targeted dropout strategies beyond uniform random dropout. All experiments are conducted using the LLFF dataset and the Binocular3DGS baseline. Below, we summarize the design and evaluation of three dropout variants.

Concrete Dropout. We implement a variant of Concrete Dropout [59] by learning a per-Gaussian dropout probability $p _ { i } \in ( 0 , 1 )$ . During training, we sample a soft mask $z _ { i }$ using the Binary Concrete distribution:

$$
z _ {i} = \operatorname {S i g m o i d} \left(\frac {\log \left(p _ {i}\right) - \log \left(1 - p _ {i}\right) + \log \left(u _ {i}\right) - \log \left(1 - u _ {i}\right)}{\tau}\right), \quad u _ {i} \sim \mathcal {U} (0, 1) \tag {18}
$$

where $\tau = 0 . 1$ is a temperature hyperparameter. The final Gaussian opacity is updated as $o _ { i } \gets$ $o _ { i } \cdot \left( 1 - z _ { i } \right)$ .

This method allows end-to-end learning of dropout uncertainty. However, under sparse-view settings, we find that the soft mask introduces insufficient regularization, resulting in significant degradation.

Density-based Dropout. We hypothesize that Gaussians in dense spatial regions are more likely to over co-adapt. Hence, we compute nearest-neighbor density scores and assign dropout probabilities proportionally. Specifically, we assign higher dropout rates to denser regions and lower rates to sparser ones. Dropout rates are linearly mapped from 0.2 (sparsest) to 0.5 (densest).

Although this strategy introduces a more selective regularization mechanism and achieves noticeable improvement over the baseline, it leads to a larger number of remaining Gaussians compared to random dropout. Moreover, it does not yield a clear advantage in rendering quality and in some cases even underperforms the uniform random dropout strategy.

Geometry-aware Dropout. To account for high-order geometric co-adaptation, we estimate local geometric complexity by computing structural variation among each Gaussian’s nearest neighbors. However, the computational cost of this strategy—approximately $\mathcal { O } ( N ^ { 3 } )$ for $N$ Gaussians—renders it infeasible in practice. Thus, we omit this strategy from ablation studies.

Table 13: Comparison of dropout strategies on LLFF using the Binocular3DGS baseline.   

<table><tr><td>Setting</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>Train CA ↓</td><td>Test CA ↓</td><td>Final GS Count</td></tr><tr><td>baseline</td><td>21.44</td><td>0.751</td><td>0.168</td><td>0.001845</td><td>0.001951</td><td>102021</td></tr><tr><td>w/ random dropout</td><td>22.12</td><td>0.777</td><td>0.154</td><td>0.000875</td><td>0.000978</td><td>122340</td></tr><tr><td>w/ concrete dropout</td><td>20.88</td><td>0.731</td><td>0.205</td><td>0.004680</td><td>0.005320</td><td>22959</td></tr><tr><td>w/ density-based dropout</td><td>22.05</td><td>0.773</td><td>0.158</td><td>0.000478</td><td>0.000536</td><td>150968</td></tr><tr><td>w/ geometry-aware dropout</td><td colspan="6">Too costly; computational complexity estimated as O(N3)</td></tr></table>

As shown in Table 13, while concrete and density-based dropout offer additional perspectives on targeted regularization, our experiments show that uniform random dropout remains the most effective

and practical solution under sparse-view conditions. Geometry-aware strategies may hold future potential, but their high computational overhead limits immediate applicability.

# A.10 Exploration of Multi-View Learning

To further explore the impact of multi-view learning under sparse-view 3DGS settings, we implemented the official MVGS [60] using 3 input views. As shown in Table 14, the MVGS model yields significantly degraded performance across all image quality metrics under sparse-view input, suggesting its lack of adaptation to sparse supervision.

Table 14: Sparse-view MVGS performance on LLFF.   

<table><tr><td>Method</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td></tr><tr><td>MVGS [60]</td><td>15.45</td><td>0.507</td><td>0.362</td></tr></table>

We further added a simple multi-view training module on top of vanilla 3DGS, synchronizing three views per iteration $ { ( \mathrm { M V } = 3 ) }$ . This accelerates convergence due to stronger multi-view gradients, but also results in aggressive Gaussian densification and a sharp rise in co-adaptation, as indicated by the co-adaptation scores.

We assess this integration under different training iterations (1k, 3k, 5k, 10k), as shown in Table 15.

Table 15: Impact of multi-view $ { \mathrm { ( M V } } { = } 3$ ) learning on sparse-view 3DGS under different training iterations.   

<table><tr><td>Setting</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>Train CA ↓</td><td>Test CA ↓</td><td>GS Count (Avg.)</td></tr><tr><td>3DGS (10k)</td><td>19.36</td><td>0.651</td><td>0.232</td><td>0.007543</td><td>0.008206</td><td>111137</td></tr><tr><td>w/ MV (10k)</td><td>18.75</td><td>0.639</td><td>0.245</td><td>0.016841</td><td>0.024286</td><td>1144360</td></tr><tr><td>w/ MV (5k)</td><td>18.97</td><td>0.646</td><td>0.240</td><td>0.018252</td><td>0.022790</td><td>635671</td></tr><tr><td>w/ MV (3k)</td><td>19.41</td><td>0.665</td><td>0.228</td><td>0.011994</td><td>0.013679</td><td>259014</td></tr><tr><td>w/ MV (1k)</td><td>19.55</td><td>0.656</td><td>0.292</td><td>0.008352</td><td>0.008635</td><td>22910</td></tr></table>

While multi-view supervision introduces stronger signals and faster convergence, it does not consistently reduce co-adaptation scores or sparse-view artifacts. These findings suggest that multi-view strategies require additional regularization mechanisms to be effective under sparse-view reconstruction settings. Nevertheless, the direction remains promising for future exploration.

# A.11 Extended Experimental Details

To ensure fair comparisons, we adopt unified parameter settings across all scenes within each dataset. For example, while the original DNGaussian [2] uses different training configurations for each Blender scene, we apply a consistent setup across all scenes. Binocular3DGS is retrained using white backgrounds to match other methods, as its original results were obtained using black backgrounds. For co-adaptation suppression, we use a fixed dropout probability of 0.2 across all methods and datasets, based on ablations conducted on Binocular3DGS. Because each method learns a distinct opacity distribution, we tune the opacity noise scale individually for each method within [0.05, 0.8] and fix it across all scenes in the same dataset. For CA score computation, we randomly drop $50 \%$ of the contributing Gaussians for each view and calculate the pixel-wise variance across multiple renderings. The number of training iterations for each baseline follows its official implementation.

# A.12 Limitations

Although our proposed strategies—random Gaussian dropout and opacity noise injection—effectively reduce co-adaptation and enhance novel view synthesis under sparse supervision, we observe that overly suppressing co-adaptation does not always yield further improvements in rendering quality. As evidenced in our ablation studies, rendering performance tends to plateau or even degrade once co-adaptation scores fall below a certain threshold. This suggests that co-adaptation is not inherently harmful; rather, it constitutes an essential aspect of 3DGS, facilitating cooperation among Gaussians

to model fine-grained appearance and geometry. The negative effects of co-adaptation primarily emerge under sparse-view training, where excessive entanglement can lead to artifacts or overfitting. Consequently, while moderate suppression is beneficial for improving generalization, excessive suppression may compromise the model’s capacity to accurately fit scene content, ultimately limiting expressiveness. Our goal is thus not to eliminate co-adaptation entirely, but to selectively mitigate its detrimental forms. Future work may consider adaptive suppression mechanisms that dynamically balance generalization and representational fidelity.