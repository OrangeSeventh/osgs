# MVPGS: Excavating Multi-view Priors for Gaussian Splatting from Sparse Input Views

Wangze Xu1, Huachen Gao1, Shihe Shen1, Rui Peng1, Jianbo Jiao2, and Ronggang Wang $^ { 1 , 3 }$

1 School of Electronic and Computer Engineering, Peking University 2 School of Computer Science, University of Birmingham

3 Peng Cheng Laboratory xuwangze@stu.pku.edu.cn rgwang@pkusz.edu.cn

Abstract. Recently, the Neural Radiance Field (NeRF) advancement has facilitated few-shot Novel View Synthesis (NVS), which is a significant challenge in 3D vision applications. Despite numerous attempts to reduce the dense input requirement in NeRF, it still suffers from timeconsumed training and rendering processes. More recently, 3D Gaussian Splatting (3DGS) achieves real-time high-quality rendering with an explicit point-based representation. However, similar to NeRF, it tends to overfit the train views for lack of constraints. In this paper, we propose MVPGS, a few-shot NVS method that excavates the multi-view priors based on 3D Gaussian Splatting. We leverage the recent learningbased Multi-view Stereo (MVS) to enhance the quality of geometric initialization for 3DGS. To mitigate overfitting, we propose a forwardwarping method for additional appearance constraints conforming to scenes based on the computed geometry. Furthermore, we introduce a view-consistent geometry constraint for Gaussian parameters to facilitate proper optimization convergence and utilize a monocular depth regularization as compensation. Experiments show that the proposed method achieves state-of-the-art performance with real-time rendering speed. Project page: https://zezeaaa.github.io/projects/MVPGS/

Keywords: NeRF · Gaussian Splatting · Multi-view Stereo

# 1 Introduction

Given a set of posed images, novel view synthesis(NVS) aims to render images of unseen views, which has shown great importance in 3D vision applications. Recently, the neural radiance field(NeRF) [24] brought large advancements to the NVS field, which implicitly represents a scene through MLPs and applies volume rendering to generate target views. Various subsequent methods have explored enhancements to NeRF [1,2,25], yielding remarkable progress in practice. More recently, 3D Gaussian Splatting (3DGS) [17] employs a set of point-based Gaussians as scene representations, enabling efficient differentiable splatting for

![](images/ef1307e6c7c93d44f84811c160981d918937a9bc8e187807dc32660ad5acf304.jpg)

![](images/c8b851c103db148b4a5115b8744adab2088e4ef89cc19f67f71b787f016cf7b1.jpg)

![](images/1123af6bcaeecd525265a8684276c8591d5e346a2f8683ca2ed30052bc876d40.jpg)

![](images/e7d67e983853b057d5be21d8eae93966cf34498b81b13a2adcdf10b98a356e77.jpg)

![](images/f1e1baaedb751b161a3c406214227b474211b048abd104a7c35710951e833886.jpg)

![](images/b1bcbdc38809026330d6e8386b747a288d87f794eba90c0b7056af469afc6d9e.jpg)

![](images/6d59f337fe84ce06d8262f02db7c26e8e5b912071c6423888a652c96414e2346.jpg)

![](images/19e7d3f402446bd347d1a5b36f5bcd4eabeeec54b08c7196f56a9a33a9fc678a.jpg)

![](images/a665d45d4a91b4976fe9403eb8ffba2c767c1af29181c6036a88663b8db0a8a3.jpg)

![](images/ae722db08f9270ffc137407cac63cdcad34db84cd277de8326ddc5fdc302a997.jpg)

![](images/6d3ff5de88ae233151bbb41ba25a9a4baf59eff6c824d237f0d823c184843355.jpg)

![](images/ea150fd7aec06d8535e756714c1325112a2595c14211d2a019dd64e80a17b264.jpg)  
Fig. 1: Qualitative Results on LLFF and DTU Datasets under High-Resolution Setting with 3-view Inputs. Compared with NeRF, the proposed method maintains high-fidelity quality in high-frequency regions and meanwhile achieves competitive training and rendering speed for few-shot NVS.

optimization and achieving high-quality, real-time rendering. While NeRF and 3DGS show impressive results in NVS, both methods require a substantial number of images for training. However, in real-world applications such as robotics and VR/AR, available views are often much sparser. In few-shot situations, these methods struggle to learn accurate 3D structures without enough constraints across views and the performance degrades drastically due to overfitting on training views [8]. To achieve higher quality and efficiency in few-shot NVS, numerous methods have been developed and most of them are built upon NeRF for improvements. Some methods propose additional constraints [13,18,20,26] as regularization to prevent overfitting. Some introduce priors [8, 32, 35, 36, 40, 41], such as depth, to guide NeRF to learn proper scene geometry. However, the rendering quality of these methods remains to be improved and they still suffer from time-consuming training and rendering processes due to the implicit representation and volume rendering.

In this paper, we propose MVPGS, a few-shot NVS method based on 3D Gaussian Splatting [17], which leverages recent learning-based Multi-view Stereo [11, 48, 49] to excavate more cues from sparse input views, achieving both highquality and high-speed rendering. Similar to NeRF, 3DGS encounters overfitting problems during optimization under limited view constraints. However, unlike NeRF’s blank MLPs, 3DGS’s initial points contain part of the appearance and geometry priors of scenes. The proposed method explores the potential information from this explicit initialization to alleviate overfitting and preserve accurate geometries of scenes during optimization.

Specifically, we use MVSFormer [4] to estimate dense view-consistent depths as initialization for 3D Gaussians. Our experiments (see in Tab. 1) show that the optimization of 3DGS benefits well from such richer initial information compared with original COLMAP’s [33,34] outputs, especially in few-shot situations.

Furthermore, to mitigate overfitting, we utilize a forward-warping method [15] to conduct additional appearance constraints conforming to scenes for other unseen observations, which can be seamlessly integrated with the initial positions of 3DGS derived from MVS. Since the warped locations might be floating-point numbers and not exactly aligned with an image grid, we utilize reversed bilinear sampling [42] to distribute colors to the local regions. Our approach differs from previous methods [6, 20] (as illustrated in Fig.3) where the appearance for constraints is fetched using the rendered depth of target view, which is called ’backward warping’ as discussed in [42]. While these methods enhance the consistency between views, converging for large variations of camera poses in sparse views is difficult. Besides, compared to approaches [22, 26, 44] that rely on plausible signals from other models, e.g. normalizing flow model [9] or diffusion model [12], to supervise the rendering of unseen views, our method provides appearance information that conforms to scenes through geometric solutions. More importantly, our approach naturally adapts to 3DGS’s initialization and broadens the scope of available training data, even if it is derived from known views.

Furthermore, the position parameters in 3DGS are directly updated by the back-propagation gradient, which may lead to deviations from accurate geometry during few-shot optimization (see leaves in Fig. 7). To facilitate convergence during optimization, we introduce a loss between 3DGS’s geometry and the confident geometric structure computed from MVS. Additionally, MVS may have poor performance in areas such as textureless and low overlap [49], we incorporate monocular depth priors [31] to further constrain the global geometry of scenes and mitigate the influence of inaccurate warped appearance priors caused by imprecise MVS depths.

Our contributions include

– We propose a novel paradigm for few-shot Novel View Synthesis (NVS) which utilizes an efficient point-based Gaussian representation and is seamlessly integrated with geometric priors from Multi-View Stereo (MVS).   
We introduce forward warping for Gaussian initialization obtained from MVS to extract potential appearance information as constraints for unseen views. Additionally, we employ geometry constraints to ensure the proper convergence of 3D Gaussians.   
– Experiments on LLFF, DTU, NVS-RGBD, and Tanks and Temples datasets demonstrate our method’s state-of-the-art performance while maintaining real-time rendering speed.

# 2 Related Work

Neural Representations for 3D Reconstruction. Neural Radience Field (NeRF) [24] has shown great power in novel view synthesis. Different from previous explicit scene representations such as point clouds, voxels, and meshes, NeRF is a compact paradigm that represents scenes with MLPs implicitly. Let a NeRF be a function $f$ that maps 3D coordinates $( x , y , z )$ and view direction $d$ to corresponding color $c$ and density $\sigma$ . With the volume rendering formulation

$\begin{array} { r } { C = \sum _ { i } T _ { i } \sigma _ { i } c _ { i } } \end{array}$ [24], we can derive each pixel’s color by integrating colors and densities along a ray from the camera to the scene. NeRF brought a new paradigm for scene representations and tremendous follow-ups emerged focusing on improving the rendering quality [1, 2], accelerating [25, 37], 3D generation [21, 46, 51], dynamic scenes [10, 29], and generalizing to unseen scenes [5, 7, 27, 52]. Among them, Mip-NeRF [1] replaces point-based ray tracing with cone tracing to alleviate aliasing and Mip-NeRF360 [2] then extends Mip-NeRF to unbounded scenes. Though these methods achieve excellent rendering results, the training and rendering time (several days to hours) is unbearable. For accelerating, Instant-NGP [25] proposed a multi-resolution hash encoding to compress the training time to seconds. Recently, 3D Gaussian Splatting (3DGS) [17] has shown a great prospect for real-time rendering. Instead of time-consuming volume rendering, 3DGS takes point clouds as initialization and utilizes an alpha blending method for the rasterization. Benefitting from this explicit representation, 3DGS is highly efficient compared to NeRF. However, its performance degrades drastically with insufficient inputs due to the similar overfitting in NeRF.

Few-shot Novel View Synthesis. There are numerous pieces of research to improve the performance of NeRF with sparse input views. Some methods add additional constraints to alleviate over-fitting. RegNeRF [26] applies appearance regularization from normalizing flow model [9] and conducts depth smooth loss on unseen views. FreeNeRF [47] proposes a frequency regularization to solve the overfitting problem caused by high-frequency components. ViPNeRF [35] revises the framework of the original NeRF to output the visibility of points and regularize visibilities and depths on input views. Another branch introduces priors such as depths or semantics to supervise NeRF to learn proper information about scenes [32, 40]. DS-NeRF [8] firstly uses sparse depth generated from COLMAP [33,34] to supervise the depth distribution along a ray. SparseNeRF [41] utilizes an effective scale-invariant loss to distill geometric cues from monocular depth estimation. Diet-NeRF [13] uses CLIP [30] to add a semantic consistency between views. Different from previous few-shot NVS methods, our method is built on explicit point-based representation and achieves both real-time rendering and competitive rendering quality.

Muti-View Stereo Reconstruction. Recent learning-based MVS [4, 11, 28, 45, 48, 49, 54] has demonstrated remarkable advancements in 3D reconstruction. Typically, it constructs a cost volume by warping 2D image features into different front-parallel planes of the reference camera. Subsequently, 3D CNNs are employed for cost regularization and depth regression [49]. MVS exhibits better robustness to noise and occlusions, achieving higher accuracy compared to traditional methods [33, 34] that rely on handcrafted features for matching. Our approach leverages the MVS method [4] enhanced with Vision Transformers (ViTs) to thoroughly excavate clues from few-shot inputs and facilitate the optimization of 3DGS.

# 3 Method

Fig. 2 illustrates the overall framework of MVPGS. Our approach is built upon the highly efficient 3D Gaussian splatting [17], which employs point-based explicit representation for scenes (Sec. 3.1). To address overfitting in few-shot scenarios, we utilize a forward warping method to extract appearance information as constraints for unseen views based on geometry computed from MVS (Sec. 3.2). Moreover, we conduct view-consistent geometric regularization to preserve the accurate structure of Gaussian parameters and apply monocular depth priors as compensation during optimization (Sec. 3.3).

![](images/de380576fdda3a333091731ee0a371b042accdf5b4294276af939c3b7a2687d7.jpg)  
Fig. 2: Framework Overview. MVPGS leverages learning-based MVS to estimate dense view-consistent depth $D ^ { m v s }$ and construct a point cloud $\mathcal { P }$ for the initialization of Gaussians $\mathscr { G }$ . We excavate the computed geometry from MVS through forward warping to generate appearance priors for the supervision of unseen views. To regularize the geometry update during optimization, we introduce $L _ { C S }$ from MVS depth and $L _ { m o n o }$ from monocular depth priors to guide Gaussians to converge to proper positions.

# 3.1 Preliminary for Gaussian Splatting

3D Gaussian Splatting [17] represents scenes explicitly with a set of point-based Gaussian parameters. Each Gaussian distribution is defined by a 3D covariance matrix $\varSigma$ and a center position at point (mean) $\mathcal { X }$ in world space [17]:

$$
G (X) = e ^ {- \frac {1}{2} \mathcal {X} ^ {T} \Sigma^ {- 1} \mathcal {X}}. \tag {1}
$$

To reduce the difficulty of optimizing, $\varSigma$ is decomposed into two learnable parameters with physical significance:

$$
\boldsymbol {\Sigma} = \mathbf {R} \mathbf {S} \mathbf {S} ^ {T} \mathbf {R} ^ {T}, \tag {2}
$$

where $\mathbf { R }$ is a quaternion rotation matrix and $\mathbf { s }$ is a scaling matrix. Besides, each Gaussian also has attributions of opacity $\sigma$ and radiance $c$ represented by spherical harmonics (SH) for rendering. The complete Gaussian parameter is defined by $\mathcal { G } = \{ ( \mathcal { X } _ { i } , \mathbf { S } _ { i } , \mathbf { R } _ { i } , \sigma _ { i } , c _ { i } ) \} _ { i = 0 } ^ { i = n }$ .

When rendering, a splatting technique [17] is utilized and each 3D Gaussian is projected to 2D image space for rasterization. With a viewing transform $W$ , we can obtain the covariance $\Sigma ^ { \prime }$ in camera coordinate:

$$
\Sigma^ {\prime} = J W \Sigma W ^ {T} J ^ {T}, \tag {3}
$$

where $J$ is the Jacobian of the affine approximation of the projective transformation. After projecting Gaussians into 2D, all Gaussians covering a pixel are sorted and each pixel’s color $C$ is computed by blending the overlapping Gaussians:

$$
C = \sum_ {i \in N} T _ {i} \alpha_ {i} c _ {i}, \tag {4}
$$

where $\begin{array} { r } { T _ { i } = \prod _ { j = 1 } ^ { j = i - 1 } ( 1 - \alpha _ { j } ) _ { . } } \end{array}$ is the transmittance, $\alpha _ { i }$ is $\sigma _ { i }$ muliplied by a 2D Gaussian with covariance $\Sigma ^ { \prime }$ , and $c _ { i }$ is $i - t h$ Gaussian’s color based on spherical harmonics. The photometric loss for optimizing parameters is given by a combination of $L _ { 1 }$ and SSIM [43] loss:

$$
L _ {p h o t o} = \lambda_ {1} L _ {1} (\tilde {I}, I) + (1 - \lambda_ {1}) (1 - S S I M (\tilde {I}, I)) \tag {5}
$$

where $\hat { I }$ and $I$ are the rendered image and the ground-truth, respectively. $\lambda _ { 1 }$ is a controlling weight which is set to 0.8 in experiments.

# 3.2 Multi-view Stereo Priors for Optimization

3D Gaussian Initialization. We leverage MVSFormer [4], a learning-based MVS method enhanced by Vision Transformers (ViTs), to excavate more cues from sparse inputs. Given a set of input views $\{ V _ { i } ^ { t r a i n } = ( I _ { i } , P _ { i } ) \} _ { i = 0 } ^ { i = N }$ (where $I , P$ denote images and corresponding camera pose, respectively), we consider each view $V _ { i }$ as reference view and the remaining as source views. For each reference view, we warp all source views’ 2D features to construct a 3D cost volume and regress the depth map $D _ { i } ^ { m v s }$ . Then we employ geometric filter [49] based on depth reproject errors and areas with high consistency are indicated by masks $\{ M _ { i } \} _ { i = 0 } ^ { i = N }$ . With $\{ D _ { i } ^ { m v s } \}$ and $\{ M _ { i } \}$ , we use method in [49] to merge them into a set of 3D positions $\{ ( x _ { i } , y _ { i } , z _ { i } ) \} _ { i = 0 } ^ { \tau = n }$ , which is regarded as the mean of initial 3D Gaussian’s $\mathcal { X }$ . More details are in the supplementary material (Supp. Mat.).

Forward Warping Appearance for Unseen Views. In contrast to NeRF’s lack of scene knowledge, the initialization of Gaussian parameters incorporates potential priors about scenes. Through the ViT-based MVS model, we can acquire richer scene information compared to the original COLMAP outputs, particularly in sparse input scenarios. We further exploit these priors to alleviate

![](images/8089cc49f56ad2ccb4900aaa793fee62879a2be248432958d77f40daf2673670.jpg)  
Fig. 3: Forward Warping and Backward Warping. Forward warping (a) takes $( I _ { s r c } , D _ { s r c } ^ { m v s } , P _ { s r c } , P _ { t g t } )$ as input and output the appearance $I _ { t g t }$ in pose $P _ { { t g t } }$ based on the known geometry $D _ { s r c } ^ { m v s }$ . Owning to the warped location $p _ { t }$ is not religiously lie in the center of the grid, we adopt reversed bilinear sampling [42] to determine the color of each pixel. This is different from backward warping (b) which uses bilinear sampling to sample color from the source view according to the target view’s geometry.

overfitting in few-shot situations. The key idea is to leverage the computed geometry from MVS to obtain the appearance of unseen views around training views by forward warping, which can be seamlessly integrated into 3DGS’s pipeline. Our approach differs from previous methods [6, 20], which is termed ’backward warping’ as discussed in [42] and is used widely in self-supervised monocular depth estimation [55]. Backward warping utilizes the target view’s geometry to collect appearance from other views, while the proposed method infers the target view’s appearance based on the known view’s geometry and appearance.

Given a known training view $V _ { s r c }$ with corresponding image $I _ { s r c }$ , MVS depth Dmvs, $D _ { s r c } ^ { m v s }$ camera pose $P _ { s r c }$ and target view’s pose $P _ { { t g t } }$ , the forward warping is defined as

$$
I _ {t g t} = f w d \left(I _ {s r c}, D _ {s r c} ^ {m v s}, P _ {s r c}, P _ {t g t}\right). \tag {6}
$$

where $I _ { t g t }$ is the image in target view $V _ { t g t }$ warped from $V _ { s r c }$ . To establish a more robust mapping relationship between pixels in two views, we combine forward warping with reversed bilinear sampling [42]. The process is concluded as follows: 1) find the corresponding locations in the target view for each pixel in $V _ { s r c }$ , 2) find the nearest pixels influenced by the warped location, 3) compute the color contribution to the target view’s pixels [16]. Specifically, the coordinate relationships between $V _ { s r c }$ and $V _ { t g t }$ is

$$
p _ {t g t} \sim K P _ {t g t} ^ {- 1} P _ {s r c} D _ {s r c} ^ {m v s} K ^ {- 1} p _ {s r c}. \tag {7}
$$

where $K$ is the camera intrinsic. $p _ { s r c }$ and ${ p } _ { t g t }$ denote the pixel coordinates in $V _ { s r c }$ and the warped coordinates in $V _ { t g t }$ . Given a pixel $p _ { s } = ( x _ { s } , y _ { s } ) \in p _ { s r c }$ and its depth $d _ { s } ^ { m v s }$ in $V _ { s r c }$ , $p _ { s }$ can be backproject to a 3D point $\tau$ and then projected to $V _ { t g t }$ to get the coordinate $p _ { t } = ( x _ { t } , y _ { t } )$ . The color $c _ { t }$ at position $p _ { t }$ can be viewed as the corresponding color $I _ { s r c } ( p _ { s } )$ in $V _ { s r c }$ , under the assumption that

the color remains constant across different views. In practice, $p _ { t }$ is fractional and may not religiously lie in the pixel center. To address this problem, we utilize reversed bilinear sampling [42], which distributes the weight of the projected pixel to its nearest neighbors. Specifically, we choose the 4 nearest pixel centers $\{ ( i _ { t } ^ { m } , j _ { t } ^ { m } ) \} _ { m = 0 } ^ { m = 3 }$ } around $p _ { t }$ as the areas influenced by $p _ { t }$ (illustrated in Fig. 3). The color’s contribution to these 4 pixels from the warped point is determined by the distance [42]:

$$
w _ {t} (i, j) = \left(1 - | i - x _ {t} |\right) \left(1 - | j - y _ {t} |\right) \tag {8}
$$

With Eq. 8, pixels in target views can be colored with corresponding projected points $p _ { t }$ . Another problem is that different points may map to the same location which causes occlusion. To solve this, we align higher weights for points that are closer to the screen. Following [16], the depth weight is computed as $w _ { t } ^ { d } =$ $\frac { 1 } { ( 1 + d _ { t } ) ^ { \gamma } }$ , where $d _ { t }$ is $p _ { t }$ ’s depth in $V _ { t g t }$ . $\gamma$ is a hyperparameter given by $\gamma =$ $\frac { 5 0 } { \log ( 1 + d ^ { m a x } ) }$ , where $d ^ { m a x }$ is the maximum of projected depths in $V _ { t g t }$ for all $p _ { t } \in$ $p _ { t g t }$ [16]. The final color of the target view pixel is

$$
I _ {t g t} (i, j) = \frac {\sum_ {p _ {t} \in \Omega} w _ {t} (i , j) w _ {t} ^ {d} c _ {t}}{\sum_ {p _ {t} \in \Omega} w _ {t} (i , j) w _ {t} ^ {d}}, \tag {9}
$$

where $\varOmega$ denotes all mapped points that contributes to pixel $( i , j )$

For additional supervision in unseen views, we follow [26] to sample random pose $P ^ { \prime }$ and generate its forward warping appearance $I ^ { \prime }$ according to the Eq. 9. During optimization, we render the image ${ \hat { I } } ^ { \prime }$ with $P ^ { \prime }$ from Gaussian parameters. We use a combination of $L _ { 1 }$ and SSIM loss for supervision:

$$
L _ {f w d} = \lambda_ {2} L _ {1} (\hat {I} ^ {\prime}, I ^ {\prime}) + (1 - \lambda_ {2}) (1 - S S I M (\hat {I} ^ {\prime}, I ^ {\prime})) \tag {10}
$$

where $\lambda _ { 2 }$ is set to 0.2 in our experiments.

# 3.3 Geometric Regularization

The geometry of scenes can be reflected by the Gaussian’s mean parameter $\mathcal { X }$ , which is updated directly through back-propagate gradients during optimization. In practice, these parameters tend to have difficulty converging to correct positions when constraints from input views are insufficient. To facilitate convergence, we introduce two geometric constraints derived from MVS outputs and recent monocular depth priors [31]. It is difficult to directly control the geometry of Gaussians through regularizing these 3D positions. Therefore, similar to NeRF [8, 41, 56], we render the depth map as a proxy by blending the z-buffer of the sorted Gaussians contributing to pixels:

$$
d = \sum_ {i \in N} d _ {i} \alpha_ {i} \prod_ {j = 1} ^ {i - 1} (1 - \alpha_ {j}), \tag {11}
$$

where $d _ { i }$ is the depth of $i - t h$ Gaussian and $\alpha _ { i }$ is identical to that in Eq. 4.

Consistent Structure Regularization. The MVS depths computed in Sec. 3.2 are checked by geometric consistency and serve as the initialization for Gaussian parameters. These reliable geometric structures are expected to remain consistent throughout the optimization process. Therefore, we render the depth $D _ { i } ^ { r }$ from Gaussian parameters with Eq. 11 for $V _ { i } ^ { t r a \ i n }$ and impose a $L _ { 1 }$ loss with MVS depths in areas with high confidence:

$$
L _ {C S} = \sum \left| D ^ {r} - D ^ {m v s} \right| \odot M \tag {12}
$$

where $D ^ { m v s }$ is the MVS depth map and $M$ is the mask computed in 3.2. While the geometry in $D ^ { m v s }$ is equivalent to the initialization positions $\mathcal { X }$ and does not provide additional information about scenes, this term serves to regularize the shape to maintain consistency during optimization.

Global Geometry Regularization. MVS depth may not be consistent in certain areas. For regions lacking consistent structure regularization, we use monocular depth priors as compensation. Specifically, we utilize the ViT-based DPT [31], which is trained on large-scale datasets and demonstrates strong generalization capabilities on other scenes, to predict depth map $D _ { i } ^ { m o n o }$ for each view $V _ { i } ^ { t r a \ i n }$ . Inspired by [38, 41], we use a random rank loss to avoid the unknown scales of monocular depths and distill the relative position relationships for whole scenes including regions without MVS depth supervision. Specifically, we random sample two disjoint batches of pixel positions $S _ { 1 }$ and $S _ { 2 }$ with the same size $n _ { \scriptscriptstyle { S } }$ . The monocular rank loss is formulated as

$$
L _ {m o n o} = \sum M ^ {\prime} \max  \left(0, D ^ {r} \left(\mathcal {S} _ {1}\right) - D ^ {r} \left(\mathcal {S} _ {2}\right)\right) + \neg M ^ {\prime} \max  \left(0, D ^ {r} \left(\mathcal {S} _ {2}\right) - D ^ {r} \left(\mathcal {S} _ {1}\right)\right) \tag {13}
$$

where $M ^ { \prime } = \mathbb { I } _ { D ^ { m o n o } ( S _ { 1 } ) < D ^ { m o n o } ( S _ { 2 } ) }$ and $n _ { \cal S }$ is set to 512 in experiments.

# 3.4 Training

The total loss for optimizing 3D Gaussian parameters is

$$
L _ {t o t a l} = L _ {p h o t o} + L _ {f w d} + \beta_ {1} L _ {C S} + \beta_ {2} L _ {m o n o} \tag {14}
$$

where $\beta _ { 1 }$ and $\beta _ { 2 }$ are hyper-parameters. In practice, we sample unseen view every $\varepsilon$ iteration in which only $\mathcal { L } _ { f w d }$ is computed for optimization. Additionally, we employ the adaptive pruning and densification strategy [17] to dynamically adjust Gaussians during training. The training details are shown in Supp. Mat.

# 4 Experiments

# 4.1 Experimental Setup

Datasets. We report results on four real-world datasets, LLFF [23], DTU [14], NVS-RGBD [41] and T&T (Tanks and Temples) [3, 19]. LLFF consists of 8

complex forward-facing scenes. We use every 8-th image as the held-out test set and evenly sample from the remaining views for training. We report the performance at two different resolutions of 1/8 ( $5 0 4 \times 3 7 8$ ) and 1/4 (1008 × 756). DTU is a multi-view dataset that contains different objects placed on a table. We use the same 15 scenes and dataset split in previous methods [26,41,47] and conduct experiments at resolutions of $1 / 4$ ( $4 0 0 \times 3 0 0$ ) and 1/2 ( $8 0 0 \times 6 0 0$ ). NVS-RGBD is an RGBD dataset containing three branches, each branch consists of 8 scenes. We adopt Kinect and ZED2 for experiments with 3 given views for training and the rest for evaluation. T&T is a complex large-scale dataset containing both outdoor and indoor scenes. We use the first 50 frames of each scene for experiments and adhere to LLFF’s dataset-split scheme.

Metrics. We adopt the mean of PSNR, SSIM [43], and LPIPS [53] as quantitative metrics. For DTU, we follow previous few-shot methods [26, 41, 47] to remove the background with object masks in evaluation.

Implementation Details. Our method is built upon 3DGS [17] and implemented with Pytorch and CUDA. We use pre-trained MVSFormer [4] to get the view-consistent depth maps of training views. MVS depths are filtered according to geometric consistency and merged into point clouds [49] as the initial Gaussian positions. Considering the black background is irrelevant to objects, we use the filtered MVS depth maps with masks $M$ for DTU to only warp foreground regions. For LLFF, NVS-RGBD, and T&T datasets, we use lama [39] to inpaint the warped image for border pixels. The monocular depths for input views are estimated by DPT [31]. We report the performance of our methods with 10 $s \ ( O u r s ^ { \dagger } )$ or 20k (Ours) training iterations. We densify and prune Gaussians every 100 iterations from 500 until 5k and 10k iterations, respectively. We set $\beta _ { 1 } = 0 . 1 , \beta _ { 2 } = 0 . 0 0 5$ ( $\beta _ { 2 } = 0 . 0 1$ for DTU) in experiments. FPS metrics in Tab. 1 are tested on a single V100 GPU. For more details please refer to Supp. Mat.

# 4.2 Comparison

We compare performances with state-of-the-art per-scene optimization methods including RegNeRF [26], FreeNeRF [47], and SparseNeRF [41]. We also compare the performance of original Mip-NeRF [1] and 3DGS with sparse inputs. The training set and testing set are retained to be the same across all methods.

Comparison on DTU. We report the quantitative results of the proposed method compared to state-of-the-art NVS methods. As shown in Tab. 1, our approach outperforms the compared methods in terms of rendering quality and achieves real-time rendering speed of 366 FPS (res. 1/2), which is faster than previous NeRF methods. Fig. 4 shows the rendered images in novel views under the 1/4 resolution setting. We observed that our method performs better in capturing the overall object structure and rendering finer details in local regions. Furthermore, the point-based representation enables our approach to preserve fine details even in high-resolution settings (see Fig. 1). The overall quantitative results in Tab. 1 also indicate that our approach possesses better adaptability to high-resolution rendering in sparse input scenarios. More rendering results on DTU can be found in Supp. Mat.

Table 1: Quantitative Results on LLFF and DTU with 3 Input Views. Our approach achieves competitive performances across different resolutions. ${ \mathrm { 3 D G S ^ { * } } }$ denotes 3DGS initialized with our MVS point clouds. We mark the best , second best , and third best methods in cells, respectively.   

<table><tr><td rowspan="3">Methods</td><td colspan="9">LLFF</td><td colspan="8">DTU</td></tr><tr><td colspan="4">res. 8 ×</td><td colspan="5">res. 4 ×</td><td colspan="4">res. 4 ×</td><td colspan="4">res. 2 ×</td></tr><tr><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>FPS ↑</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>FPS ↑</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>FPS ↑</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>FPS ↑</td><td></td></tr><tr><td>3DGS</td><td>14.87</td><td>0.438</td><td>0.383</td><td>309</td><td>14.40</td><td>0.415</td><td>0.428</td><td>343</td><td>14.90</td><td>0.783</td><td>0.183</td><td>326</td><td>14.07</td><td>0.764</td><td>0.209</td><td>366</td><td></td></tr><tr><td>3DGS*</td><td>16.16</td><td>0.519</td><td>0.331</td><td>315</td><td>15.92</td><td>0.504</td><td>0.370</td><td>351</td><td>15.45</td><td>0.814</td><td>0.158</td><td>359</td><td>15.18</td><td>0.801</td><td>0.177</td><td>355</td><td></td></tr><tr><td>MipNeRF</td><td>14.62</td><td>0.351</td><td>0.495</td><td>0.07</td><td>15.53</td><td>0.416</td><td>0.490</td><td>0.03</td><td>8.68</td><td>0.571</td><td>0.353</td><td>0.18</td><td>8.86</td><td>0.607</td><td>0.344</td><td>0.05</td><td></td></tr><tr><td>RegNeRF</td><td>19.08</td><td>0.587</td><td>0.336</td><td>0.07</td><td>18.40</td><td>0.545</td><td>0.405</td><td>0.03</td><td>18.89</td><td>0.745</td><td>0.190</td><td>0.18</td><td>18.62</td><td>0.750</td><td>0.232</td><td>0.05</td><td></td></tr><tr><td>FreeNeRF</td><td>19.63</td><td>0.612</td><td>0.308</td><td>0.07</td><td>19.12</td><td>0.568</td><td>0.393</td><td>0.03</td><td>19.92</td><td>0.787</td><td>0.182</td><td>0.18</td><td>19.84</td><td>0.770</td><td>0.240</td><td>0.05</td><td></td></tr><tr><td>SparseNeRF</td><td>19.86</td><td>0.620</td><td>0.329</td><td>0.07</td><td>19.30</td><td>0.565</td><td>0.413</td><td>0.03</td><td>19.46</td><td>0.766</td><td>0.204</td><td>0.18</td><td>19.63</td><td>0.762</td><td>0.242</td><td>0.05</td><td></td></tr><tr><td>Ours†</td><td>20.54</td><td>0.727</td><td>0.194</td><td>209</td><td>19.91</td><td>0.696</td><td>0.229</td><td>193</td><td>20.65</td><td>0.877</td><td>0.099</td><td>531</td><td>20.24</td><td>0.858</td><td>0.124</td><td>425</td><td></td></tr><tr><td>Ours</td><td>20.39</td><td>0.715</td><td>0.203</td><td>132</td><td>19.70</td><td>0.681</td><td>0.241</td><td>170</td><td>20.50</td><td>0.871</td><td>0.106</td><td>365</td><td>20.26</td><td>0.851</td><td>0.130</td><td>366</td><td></td></tr></table>

![](images/9c65331a13620d500015d2f7a70792c5f1357361f43bec000e473893c11e932f.jpg)  
Fig. 4: Qualitative Results on DTU with 3 Input Views.

Comparison on LLFF. Tab. 1 presents the quantitative results of our method on the more complex scene-level LLFF dataset. Our method achieves the highest scores in all rendering quality metrics across different resolutions. In particular, the higher SSIM metrics indicate that our rendering quality aligns more closely with subjective human perception. Moreover, our approach is more practical for real-world applications for it maintains a real-time rendering speed of 132 FPS (res. 1/4). Fig. 5 illustrates the visual quality of novel views in LLFF under 1/8 resolution. In the horns and trex scenes, the proposed method, benefiting from constraints of multi-view consistent priors, preserves more accurate and complete structures compared to other methods. Quantitative metrics in Tab. 1 also demonstrate our approach achieves competitive rendering quality under high resolution, particularly in high-frequency areas (see fern in Fig. 1). For more visualizations on LLFF please refer to Supp. Mat.

Comparison on T&T and NVS-RGBD. Results in Tab.2 and Fig. 6 show that the proposed method also achieves better performance in large-scale scenes and in-the-wild situations. Compared to 3DGS and previous NeRF-based methods, our approach adopts view-consistent constraint and is capable of rendering better details in edge areas where scene geometry changes abruptly (see visual

![](images/7ebf09a6d2e75dad567eb4abf162a17d83c524118b40c5bb8a5892bc113e3c5e.jpg)  
Fig. 5: Qualitative Results on LLFF with 3 Input Views.

![](images/d43dcd165e89f5d9873abc50dcff7238330e8ab4d0a91cf5622e2ca266046706.jpg)

![](images/c3a853c4555928bd1c6a168fce3d4026b26f1dbf42988719358368ced249eea9.jpg)

![](images/3116d62bec72058760520c89854c3adfe8cbced9dca232d565df585451931e32.jpg)  
Fig. 6: Qualitative Results on T&T and NVS-RGBD with 3 Input Views.

quality on NVS-RGBD in Fig. 6). Besides, the performance on T&T demonstrates our method’s better robustness in large-scale outdoor scenes where the geometry of scenes is more complex and the variation of camera positions is quite large. Previous methods suffer from fitting the accurate geometry due to insufficient view constraints even with high-quality initialization of Gaussians (3DGS $^ *$ in Tab. 2). Our methods leverage multi-view priors for additional supervision of unseen views, which improves the quality of scene reconstruction.

Gaussian Initialization. In Tab. 1 and Tab. 2, we report quantitative results of the original 3DGS equipped with our MVS point clouds (3DGS $^ *$ ). 3DGS with our MVS initialization outperforms its counterpart with COLMAP points in all metrics. This shows that the learning-based MVS can provide richer initialization (please refer to Supp. Mat.), which contributes to the subsequent optimization. However, the improvement brought by only replacing better initialization is limited since the overfitting problem during few-shot optimization still exists.

Table 2: Quantitative Results on T&T and NVS-RGBD with 3 Input Views.   

<table><tr><td rowspan="2">Methods</td><td colspan="3">NVS-RGBD(ZED2)</td><td colspan="3">NVS-RGBD(Kinect)</td><td colspan="3">T&amp;T</td></tr><tr><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td></tr><tr><td>3DGS*(MVS init.)</td><td>21.95</td><td>0.749</td><td>0.252</td><td>20.59</td><td>0.770</td><td>0.274</td><td>22.05</td><td>0.769</td><td>0.207</td></tr><tr><td>FreeNeRF</td><td>24.74</td><td>0.780</td><td>0.269</td><td>26.47</td><td>0.856</td><td>0.206</td><td>18.49</td><td>0.533</td><td>0.463</td></tr><tr><td>SparseNeRF</td><td>26.26</td><td>0.805</td><td>0.261</td><td>26.30</td><td>0.848</td><td>0.232</td><td>20.62</td><td>0.611</td><td>0.414</td></tr><tr><td>Ours</td><td>26.62</td><td>0.841</td><td>0.185</td><td>27.04</td><td>0.887</td><td>0.151</td><td>25.57</td><td>0.846</td><td>0.139</td></tr></table>

Table 3: Quantitative Results with Different Input Views on LLFF. The proposed method achieves the best in most metrics under different input-view settings.   

<table><tr><td rowspan="2">Methods</td><td colspan="3">2 view</td><td colspan="3">3 view</td><td colspan="3">4 view</td><td colspan="3">5 view</td></tr><tr><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td></tr><tr><td>3D-GS</td><td>13.39</td><td>0.322</td><td>0.459</td><td>14.87</td><td>0.438</td><td>0.383</td><td>16.78</td><td>0.541</td><td>0.321</td><td>18.21</td><td>0.606</td><td>0.284</td></tr><tr><td>Mip-NeRF</td><td>12.44</td><td>0.205</td><td>0.581</td><td>14.62</td><td>0.351</td><td>0.495</td><td>19.41</td><td>0.628</td><td>0.311</td><td>20.84</td><td>0.667</td><td>0.284</td></tr><tr><td>RegNeRF</td><td>16.32</td><td>0.404</td><td>0.442</td><td>19.08</td><td>0.587</td><td>0.336</td><td>21.10</td><td>0.692</td><td>0.271</td><td>21.81</td><td>0.712</td><td>0.258</td></tr><tr><td>FreeNeRF</td><td>16.99</td><td>0.473</td><td>0.366</td><td>19.63</td><td>0.612</td><td>0.308</td><td>21.28</td><td>0.703</td><td>0.255</td><td>22.57</td><td>0.725</td><td>0.247</td></tr><tr><td>SparseNeRF</td><td>17.44</td><td>0.447</td><td>0.423</td><td>19.86</td><td>0.620</td><td>0.329</td><td>21.42</td><td>0.696</td><td>0.283</td><td>21.89</td><td>0.695</td><td>0.288</td></tr><tr><td>Ours</td><td>18.53</td><td>0.607</td><td>0.280</td><td>20.39</td><td>0.715</td><td>0.203</td><td>21.28</td><td>0.750</td><td>0.180</td><td>22.18</td><td>0.773</td><td>0.164</td></tr></table>

Training Views. Tab. 3 shows the performance of the proposed methods in different input-view settings compared to other methods on LLFF under 1/8 resolution. Our method excels in most metrics, demonstrating robust performance across various training view selections. Moreover, the proposed method maintains competitive performance even in the 2-view extremely sparse setting.

# 4.3 Ablation Studies

In this section, we ablate our design choices on the LLFF dataset with the 3-view input setting under 1/8 resolution.

![](images/a93dc26625d92edd7d4463fec5fc7b555106a5d94d35bf3d316203411c0937e6.jpg)  
Fig. 7: Ablation Study of Visual Quality. We compare the RGB and depth of novel views to verify the effectiveness of components in our method.

Forward Warping Prior. Tab. 4 shows that the performance degrades significantly when the forward-warping appearance constraint for unseen views is

Table 4: Quantitative Ablation Table 5: Impact of pre-trained MVS Results on the LLFF Dataset. models on LLFF Dataset.   

<table><tr><td>Methods</td><td colspan="3">PSNR ↑ SSIM ↑ LPIPS ↓</td><td>LLFF</td><td colspan="3">PSNR ↑ SSIM ↑ LPIPS ↓</td></tr><tr><td>Baseline</td><td>14.87</td><td>0.438</td><td>0.383</td><td rowspan="2">Baseline</td><td rowspan="2">14.87</td><td rowspan="2">0.438</td><td rowspan="2">0.383</td></tr><tr><td>Baseline w/ mvs pc</td><td>16.16</td><td>0.519</td><td>0.331</td></tr><tr><td>Ours w/o Lfwd</td><td>17.32</td><td>0.563</td><td>0.306</td><td>DTU</td><td>20.39</td><td>0.715</td><td>0.203</td></tr><tr><td>Ours w/o LCS</td><td>20.06</td><td>0.699</td><td>0.218</td><td>BlendedMVS</td><td>20.17</td><td>0.709</td><td>0.213</td></tr><tr><td>Ours w/o Lmono</td><td>20.17</td><td>0.708</td><td>0.209</td><td>DTU and BlendedMVS ft</td><td>20.34</td><td>0.722</td><td>0.202</td></tr><tr><td>Ours</td><td>20.39</td><td>0.715</td><td>0.203</td><td></td><td></td><td></td><td></td></tr></table>

absent. In the room scene in Fig. 7, the quality of the novel view appears blurry without $\mathcal { L } _ { f w d }$ , indicating poor geometries of the scene caused by overfitting. Leveraging appearance priors computed from MVS, our method learns more reasonable Gaussian parameters and achieves higher-quality rendering results.

Consistent Structure Regularization. The leaves scene in Fig. 7 illustrates that the proposed consistent depth loss contributes to maintaining proper positions during optimization. Though Gaussian parameters $\mathcal { X }$ are initialized with the corresponding point clouds in the green box, they tend to overfit to improper positions in complex scenes. Our approach corrects geometric errors during optimization by utilizing confident view-consistent depths for regularization. Quantitative results in Tab. 4 also demonstrate the effectiveness of this constraint.

Global Geometry Regularization. Tab. 4 and Fig. 7 also demonstrates the improvement from monocular depth priors. In regions where MVS depths are filtered out due to insufficient view consistency (Sec. 3.2), Gaussians may encounter difficulty in fitting the geometry and appearance of scenes (as observed in the fern scene in Fig. 7). With the compensatory constraint of monocular depth, our method can learn more reasonable geometric structures.

Different Pre-trained MVS Models. We test the performance with different pre-trained models. Specifically, we test models trained on BlendedMVS [50], DTU [14] and also trained on DTU then finetuned on BlendedMVS. Tab. 5 demonstrates our approach is robust to the pre-trained data of MVS model.

# 5 Conclusion

In this paper, we propose a novel paradigm for real-time few-shot novel view synthesis based on 3D Gaussian Splatting. The key insight is to excavate the multiview cues derived from the data-driven MVS method for limited input views. The geometry computed from MVS serves as the initialization of Gaussians for capturing more information about scenes. To alleviate overfitting, we introduce a forward warping method to generate appearance priors for unseen views. To facilitate convergence during optimization, we propose a view-consistent depth loss in regions with confident geometry and also a monocular depth loss for additional geometry constraints. Experiments show that our method achieves state-of-the-art performance in the task of few-shot novel view synthesis.

Limitation. The proposed method mitigates the overfitting problem during optimization with the view-consistent appearance priors, but it does not deal with the light variation of non-Lambertian surfaces.

# Acknowledgments

This work is financially supported by Outstanding Talents Training Fund in Shenzhen, Shenzhen Science and Technology Program-Shenzhen Cultivation of Excellent Scientific and Technological Innovation Talents project (Grant No. RCJC20200714114435057), Shenzhen Science and Technology Program-Shenzhen Hong Kong joint funding project (Grant No. SGDX20211123144400001), Guangdong Provincial Key Laboratory of Ultra High Definition Immersive Media Technology, National Natural Science Foundation of China U21B2012, R24115SG MIGU-PKU META VISION TECHNOLOGY INNOVATION LAB. Jianbo Jiao is supported by the Royal Society Short Industry Fellowship (SIF\R1\231009).

# References

1. Barron, J.T., Mildenhall, B., Tancik, M., Hedman, P., Martin-Brualla, R., Srinivasan, P.P.: Mip-nerf: A multiscale representation for anti-aliasing neural radiance fields. In: Proceedings of the IEEE/CVF International Conference on Computer Vision. pp. 5855–5864 (2021)   
2. Barron, J.T., Mildenhall, B., Verbin, D., Srinivasan, P.P., Hedman, P.: Mipnerf 360: Unbounded anti-aliased neural radiance fields. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 5470– 5479 (2022)   
3. Bian, W., Wang, Z., Li, K., Bian, J.W., Prisacariu, V.A.: Nope-nerf: Optimising neural radiance field with no pose prior. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 4160–4169 (2023)   
4. Cao, C., Ren, X., Fu, Y.: Mvsformer: Learning robust image representations via transformers and temperature-based depth for multi-view stereo. arXiv preprint arXiv:2208.02541 (2022)   
5. Chen, A., Xu, Z., Zhao, F., Zhang, X., Xiang, F., Yu, J., Su, H.: Mvsnerf: Fast generalizable radiance field reconstruction from multi-view stereo. In: Proceedings of the IEEE/CVF International Conference on Computer Vision. pp. 14124–14133 (2021)   
6. Chen, D., Liu, Y., Huang, L., Wang, B., Pan, P.: Geoaug: Data augmentation for few-shot nerf with geometry constraints. In: European Conference on Computer Vision. pp. 322–337. Springer (2022)   
7. Chibane, J., Bansal, A., Lazova, V., Pons-Moll, G.: Stereo radiance fields (srf): Learning view synthesis for sparse views of novel scenes. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 7911– 7920 (2021)   
8. Deng, K., Liu, A., Zhu, J.Y., Ramanan, D.: Depth-supervised nerf: Fewer views and faster training for free. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 12882–12891 (2022)   
9. Dinh, L., Sohl-Dickstein, J., Bengio, S.: Density estimation using real nvp. arXiv preprint arXiv:1605.08803 (2016)   
10. Fridovich-Keil, S., Meanti, G., Warburg, F.R., Recht, B., Kanazawa, A.: K-planes: Explicit radiance fields in space, time, and appearance. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 12479– 12488 (2023)

11. Gu, X., Fan, Z., Zhu, S., Dai, Z., Tan, F., Tan, P.: Cascade cost volume for high-resolution multi-view stereo and stereo matching. In: Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. pp. 2495–2504 (2020)   
12. Ho, J., Jain, A., Abbeel, P.: Denoising diffusion probabilistic models. Advances in neural information processing systems 33, 6840–6851 (2020)   
13. Jain, A., Tancik, M., Abbeel, P.: Putting nerf on a diet: Semantically consistent few-shot view synthesis. In: Proceedings of the IEEE/CVF International Conference on Computer Vision. pp. 5885–5894 (2021)   
14. Jensen, R., Dahl, A., Vogiatzis, G., Tola, E., Aanæs, H.: Large scale multi-view stereopsis evaluation. In: Proceedings of the IEEE conference on computer vision and pattern recognition. pp. 406–413 (2014)   
15. Johnson, J., Cao, A., Rockwell, C.: Real-time novel view synthesis with forward warping and depth (Nov 9 2023), uS Patent App. 17/739,572   
16. Kanchana, V., Somraj, N., Yadwad, S., Soundararajan, R.: Revealing disocclusions in temporal view synthesis through infilling vector prediction. In: Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision. pp. 3541– 3550 (2022)   
17. Kerbl, B., Kopanas, G., Leimkühler, T., Drettakis, G.: 3d gaussian splatting for real-time radiance field rendering. ACM Transactions on Graphics 42(4) (2023)   
18. Kim, M., Seo, S., Han, B.: Infonerf: Ray entropy minimization for few-shot neural volume rendering. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 12912–12921 (2022)   
19. Knapitsch, A., Park, J., Zhou, Q.Y., Koltun, V.: Tanks and temples: Benchmarking large-scale scene reconstruction. ACM Transactions on Graphics (ToG) 36(4), 1–13 (2017)   
20. Kwak, M.S., Song, J., Kim, S.: Geconerf: Few-shot neural radiance fields via geometric consistency. arXiv preprint arXiv:2301.10941 (2023)   
21. Liu, R., Wu, R., Van Hoorick, B., Tokmakov, P., Zakharov, S., Vondrick, C.: Zero-1-to-3: Zero-shot one image to 3d object. In: Proceedings of the IEEE/CVF International Conference on Computer Vision. pp. 9298–9309 (2023)   
22. Liu, X., Kao, S.h., Chen, J., Tai, Y.W., Tang, C.K.: Deceptive-nerf: Enhancing nerf reconstruction using pseudo-observations from diffusion models. arXiv preprint arXiv:2305.15171 (2023)   
23. Mildenhall, B., Srinivasan, P.P., Ortiz-Cayon, R., Kalantari, N.K., Ramamoorthi, R., Ng, R., Kar, A.: Local light field fusion: Practical view synthesis with prescriptive sampling guidelines. ACM Transactions on Graphics (TOG) 38(4), 1–14 (2019)   
24. Mildenhall, B., Srinivasan, P.P., Tancik, M., Barron, J.T., Ramamoorthi, R., Ng, R.: Nerf: Representing scenes as neural radiance fields for view synthesis. Communications of the ACM 65(1), 99–106 (2021)   
25. Müller, T., Evans, A., Schied, C., Keller, A.: Instant neural graphics primitives with a multiresolution hash encoding. ACM Transactions on Graphics (ToG) 41(4), 1– 15 (2022)   
26. Niemeyer, M., Barron, J.T., Mildenhall, B., Sajjadi, M.S., Geiger, A., Radwan, N.: Regnerf: Regularizing neural radiance fields for view synthesis from sparse inputs. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 5480–5490 (2022)   
27. Peng, R., Gu, X., Tang, L., Shen, S., Yu, F., Wang, R.: Gens: Generalizable neural surface reconstruction from multi-view images. Advances in Neural Information Processing Systems 36, 56932–56945 (2023)

28. Peng, R., Wang, R., Wang, Z., Lai, Y., Wang, R.: Rethinking depth estimation for multi-view stereo: A unified representation. In: Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. pp. 8645–8654 (2022)   
29. Pumarola, A., Corona, E., Pons-Moll, G., Moreno-Noguer, F.: D-nerf: Neural radiance fields for dynamic scenes. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 10318–10327 (2021)   
30. Radford, A., Kim, J.W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., et al.: Learning transferable visual models from natural language supervision. In: International conference on machine learning. pp. 8748–8763. PMLR (2021)   
31. Ranftl, R., Bochkovskiy, A., Koltun, V.: Vision transformers for dense prediction. In: Proceedings of the IEEE/CVF international conference on computer vision. pp. 12179–12188 (2021)   
32. Roessle, B., Barron, J.T., Mildenhall, B., Srinivasan, P.P., Nießner, M.: Dense depth priors for neural radiance fields from sparse input views. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 12892–12901 (2022)   
33. Schonberger, J.L., Frahm, J.M.: Structure-from-motion revisited. In: Proceedings of the IEEE conference on computer vision and pattern recognition. pp. 4104–4113 (2016)   
34. Schönberger, J.L., Zheng, E., Frahm, J.M., Pollefeys, M.: Pixelwise view selection for unstructured multi-view stereo. In: Computer Vision–ECCV 2016: 14th European Conference, Amsterdam, The Netherlands, October 11-14, 2016, Proceedings, Part III 14. pp. 501–518. Springer (2016)   
35. Somraj, N., Soundararajan, R.: Vip-nerf: Visibility prior for sparse input neural radiance fields. arXiv preprint arXiv:2305.00041 (2023)   
36. Song, J., Park, S., An, H., Cho, S., Kwak, M.S., Cho, S., Kim, S.: Därf: Boosting radiance fields from sparse input views with monocular depth adaptation. Advances in Neural Information Processing Systems 36 (2024)   
37. Sun, C., Sun, M., Chen, H.T.: Direct voxel grid optimization: Super-fast convergence for radiance fields reconstruction. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 5459–5469 (2022)   
38. Sun, L., Bian, J.W., Zhan, H., Yin, W., Reid, I., Shen, C.: Sc-depthv3: Robust selfsupervised monocular depth estimation for dynamic scenes. IEEE Transactions on Pattern Analysis and Machine Intelligence (2023)   
39. Suvorov, R., Logacheva, E., Mashikhin, A., Remizova, A., Ashukha, A., Silvestrov, A., Kong, N., Goka, H., Park, K., Lempitsky, V.: Resolution-robust large mask inpainting with fourier convolutions. In: Proceedings of the IEEE/CVF winter conference on applications of computer vision. pp. 2149–2159 (2022)   
40. Uy, M.A., Martin-Brualla, R., Guibas, L., Li, K.: Scade: Nerfs from space carving with ambiguity-aware depth estimates. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 16518–16527 (2023)   
41. Wang, G., Chen, Z., Loy, C.C., Liu, Z.: Sparsenerf: Distilling depth ranking for few-shot novel view synthesis. arXiv preprint arXiv:2303.16196 (2023)   
42. Wang, Y., Yang, Y., Yang, Z., Zhao, L., Wang, P., Xu, W.: Occlusion aware unsupervised learning of optical flow. In: Proceedings of the IEEE conference on computer vision and pattern recognition. pp. 4884–4893 (2018)   
43. Wang, Z., Bovik, A.C., Sheikh, H.R., Simoncelli, E.P.: Image quality assessment: from error visibility to structural similarity. IEEE transactions on image processing 13(4), 600–612 (2004)

44. Wynn, J., Turmukhambetov, D.: Diffusionerf: Regularizing neural radiance fields with denoising diffusion models. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 4180–4189 (2023)   
45. Xiong, K., Peng, R., Zhang, Z., Feng, T., Jiao, J., Gao, F., Wang, R.: Cl-mvsnet: Unsupervised multi-view stereo with dual-level contrastive learning. In: Proceedings of the IEEE/CVF International Conference on Computer Vision. pp. 3769– 3780 (2023)   
46. Xu, J., Wang, X., Cheng, W., Cao, Y.P., Shan, Y., Qie, X., Gao, S.: Dream3d: Zero-shot text-to-3d synthesis using 3d shape prior and text-to-image diffusion models. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 20908–20918 (2023)   
47. Yang, J., Pavone, M., Wang, Y.: Freenerf: Improving few-shot neural rendering with free frequency regularization. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 8254–8263 (2023)   
48. Yang, J., Mao, W., Alvarez, J.M., Liu, M.: Cost volume pyramid based depth inference for multi-view stereo. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 4877–4886 (2020)   
49. Yao, Y., Luo, Z., Li, S., Fang, T., Quan, L.: Mvsnet: Depth inference for unstructured multi-view stereo. In: Proceedings of the European conference on computer vision (ECCV). pp. 767–783 (2018)   
50. Yao, Y., Luo, Z., Li, S., Zhang, J., Ren, Y., Zhou, L., Fang, T., Quan, L.: Blendedmvs: A large-scale dataset for generalized multi-view stereo networks. In: Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. pp. 1790–1799 (2020)   
51. Ye, J., Wang, P., Li, K., Shi, Y., Wang, H.: Consistent-1-to-3: Consistent image to 3d view synthesis via geometry-aware diffusion models. arXiv preprint arXiv:2310.03020 (2023)   
52. Yu, A., Ye, V., Tancik, M., Kanazawa, A.: pixelnerf: Neural radiance fields from one or few images. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 4578–4587 (2021)   
53. Zhang, R., Isola, P., Efros, A.A., Shechtman, E., Wang, O.: The unreasonable effectiveness of deep features as a perceptual metric. In: Proceedings of the IEEE conference on computer vision and pattern recognition. pp. 586–595 (2018)   
54. Zhang, Z., Peng, R., Hu, Y., Wang, R.: Geomvsnet: Learning multi-view stereo with geometry perception. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 21508–21518 (2023)   
55. Zhou, T., Brown, M., Snavely, N., Lowe, D.G.: Unsupervised learning of depth and ego-motion from video. In: Proceedings of the IEEE conference on computer vision and pattern recognition. pp. 1851–1858 (2017)   
56. Zhu, Z., Fan, Z., Jiang, Y., Wang, Z.: Fsgs: Real-time few-shot view synthesis using gaussian splatting. arXiv preprint arXiv:2312.00451 (2023)

# Supplementary Material

# A More Results

# A.1 Visual Quality

Fig. 8, Fig. 9 illustrate the qualitative results of our approach on DTU and LLFF datasets under high-resolution settings with three input views. These visualizations demonstrate our method’s ability to capture finer details in high-frequency regions compared to NeRF-based approaches. Fig. 10 shows more rendering results on T&T and NVS-RGBD datasets, demonstrating our method’s robustness in complex large-scale scenes and in-the-wild scenarios.

![](images/fc5220d9e375c4af731d99ce24aed8ee1aa01b98f0d54de6c2ceea72e4ff5d02.jpg)  
Fig. 8: Qualitative Results on DTU with 3 Input Views (res. 1/2).

![](images/b66f8c747af9b472e494bc0cfa6ecb33e2cf98bc0b08ab0f862a05064be03b7f.jpg)  
Fig. 9: Qualitative Results on LLFF with 3 Input Views (res. 1/4).

![](images/4d0282ee5cfa93d97588d5303c326f3914b5730a27fc9145f43f3990f7d2d7c9.jpg)  
Fig. 10: Qualitative Results on T&T (the first two rows) and NVS-RGBD (the last two rows) with 3 Input Views.

# A.2 Different Input Views

Tab. 6 shows the quantitative results with different input views on DTU (res. 1/4). Similar to the results in Tab. 3, our method achieves competitive results in most metrics on DTU, which demonstrates our robustness in different training views. Fig. 12 and Fig. 13 illustrate the visual quality with only 2-view inputs. Our method can still render reasonable results, even in such an extremely sparse situation. The visualizations of rendered depths in novel views (Fig. 11) suggest that our approach can catch accurate geometric structures of scenes in few-shot situations. Fig. 14 gives the qualitative results with more input views (5 views). It shows that our method still outperforms in finer details regions.

Table 6: Quantitative Results with Different Input Views on DTU.   

<table><tr><td rowspan="2">Methods</td><td colspan="3">2 view</td><td colspan="3">3 view</td><td colspan="3">4 view</td><td colspan="3">5 view</td></tr><tr><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td></tr><tr><td>3DGS</td><td>12.91</td><td>0.728</td><td>0.226</td><td>14.90</td><td>0.783</td><td>0.183</td><td>18.01</td><td>0.840</td><td>0.132</td><td>21.62</td><td>0.886</td><td>0.092</td></tr><tr><td>Mip-NeRF</td><td>8.39</td><td>0.561</td><td>0.365</td><td>8.68</td><td>0.571</td><td>0.353</td><td>15.57</td><td>0.692</td><td>0.245</td><td>18.35</td><td>0.758</td><td>0.202</td></tr><tr><td>RegNeRF</td><td>16.51</td><td>0.711</td><td>0.236</td><td>18.89</td><td>0.745</td><td>0.190</td><td>19.89</td><td>0.783</td><td>0.177</td><td>21.91</td><td>0.829</td><td>0.147</td></tr><tr><td>FreeNeRF</td><td>15.47</td><td>0.694</td><td>0.247</td><td>19.92</td><td>0.787</td><td>0.182</td><td>21.04</td><td>0.802</td><td>0.185</td><td>22.35</td><td>0.819</td><td>0.175</td></tr><tr><td>SparseNeRF</td><td>17.21</td><td>0.715</td><td>0.238</td><td>19.46</td><td>0.766</td><td>0.204</td><td>20.69</td><td>0.800</td><td>0.190</td><td>22.05</td><td>0.820</td><td>0.178</td></tr><tr><td>Ours</td><td>17.55</td><td>0.823</td><td>0.147</td><td>20.50</td><td>0.871</td><td>0.106</td><td>21.57</td><td>0.887</td><td>0.091</td><td>22.87</td><td>0.899</td><td>0.080</td></tr></table>

![](images/bed1f794872fbd31dc0f50be513970ef9d8372780a36bee396a493e3ef2f566b.jpg)  
Fig. 11: Depths Visualization on LLFF with 2 Input Views (res. 1/8).

![](images/f03b0155d3da6d526f890336073bc230d06988ca5ff7e4a0f946b1b7e9a56fed.jpg)  
Fig. 12: Qualitative Results on LLFF with 2 Input Views (res. 1/8).

![](images/1d403080f6f6d28c444f79bbebbfcca7c4ab2ae8386d220f96da5539eb12323d.jpg)  
Fig. 13: Qualitative Results on DTU with 2 Input Views (res. 1/4).

![](images/55652b40bd414e6c92a9ee723bd0b360d9665b4970f39742bd9f6ff39e819204.jpg)  
FreeNeRF   
SparseNeRF

![](images/8f5952b68ef0118d9981ad2bf398074c534cfd42d854d58db7c303dac108fa58.jpg)  
Ours

![](images/9195d536348e6122ba5600cea2b9cddcddce31ea6476fa4edab8e2be4b1f51a2.jpg)

![](images/21e6eb10df34ce9ae0104d5290fa20949359924c8bfb1acdf548fcaf0f064098.jpg)

![](images/e283ed74befa231ab1f01c30386225150186e02d00e1a8302648b762f8245add.jpg)

![](images/67120026e305a272e668ef898334422df6b4e89b3973402e10164645118bc379.jpg)

![](images/9e300078f0b5c4ccce6a80e820e4e1a93bce57ac68142903fb11c14e25d1fcfa.jpg)

![](images/efd73a94c1cf6bb8453598db1bd846b64873eacd026d27b7a95fc3766e655501.jpg)

![](images/7d701a752d7f213cce4138d0b8301e732a8d78a257131867fa4e2d01f8fc7f48.jpg)

![](images/a0a64d4bbd5021fed2827e7fcc31e35cbc31c10c92ca8c65cfef894016860e74.jpg)

![](images/2f9ace0ceff502e26d9653c7a4c6d3e09b7bde6bcdd000e2981748eb70dc893d.jpg)

![](images/cf6c9a75beeb38beed71403d9325ee7203826b6571bb52c4981210b7d81c7990.jpg)  
Fig. 14: Qualitative Results on LLFF (res. 1/8, the first three rows) and DTU (res. 1/4, the last three rows) with 5 Input Views.

# A.3 Visualization of Different Gaussian Initialization

Fig. 15 compares visualizations of COLMAP points and our points derived from MVSFormer [4] on LLFF and DTU datasets. It shows that learning-based methods can offer more comprehensive initial positions in few-shot scenarios, thereby facilitating subsequent optimization of Gaussian parameters, as indicated by the metrics in Tab. 1.

![](images/4a5b09d54d090df945537dfd51cf9e4461d303b537a40c7acefe5690fc9d3333.jpg)  
Fig. 15: Visualizations of Initial Points for LLFF (the first three rows) and DTU (the last three rows) with 3 Input Views.

# B Experiment Details

# B.1 Datasets

We follow previous methods [26,41,47] for the splits of LLFF and DTU datasets. For LLFF, we use every 8-th image as the held-out test set, and evenly sample from the remaining views for training. For DTU, we adhere to [26, 41, 47] to evaluate the proposed method on 15 selected scenes. The scan IDs include 8, 21, 30, 31, 34, 38, 40, 41, 45, 55, 63, 82, 103, 110, and 114. The images with IDs (all image IDs start from 0): 25, 22, 28, 40, 44, 48, 0, 8, 13 are used for training. We select the first 2,3,4,5 image IDs as input views in our experiments. Images with IDs: 1, 2, 9, 10, 11, 12, 14, 15, 23, 24, 26, 27, 29, 30, 31, 32, 33, 34, 35, 41, 42, 43, 45, 46, 47 are used as the novel views in evaluation. For NVS-RGBD, the 3 training views are fixed and we use images with the resolution of 960×540 and 640×360 for ZED2 and Kinect branches, respectively. For T&T, we conduct experiments on images with a resolution of 960 $\times$ 540.

# B.2 Metrics

We use the formula $- 1 0 \cdot \log _ { 1 0 } ( M S E )$ to compute the metric PSNR. We uniformly adopt the scikit-image4 python package to compute the SSIM metrics for comparison. We uniformly use lpips package5 with VGG model to compute LPIPS metrics in experiments.

# B.3 Trainging Details

Alg. 1 illustrates the details of the training procedure. We set the unseen-view sampling interval $\varepsilon = 3$ in our experiments. We follow the setting in SparseNeRF [41] to predict monocular depth maps by DPT Hybrid model.

# B.4 Details for MVS

Basic Settings We use the official codebase $^ 6$ of MVSFormer [4] to estimate each view’s depth $D ^ { m v s }$ with default settings. The input images are resized to the default resolution $1 1 5 2 ~ \times ~ 1 5 3 6$ for MVSFormer. We adopt scene bounds provided by datasets as depth ranges. The number of depth hypothesis planes is set to the default 192 for all datasets.

Pretrained Models We use official MVSFormer model pre-trained on DTU for our experiments on LLFF. For NVS-RGBD and T&T, we adopt the model pretrained on DTU and fine-tuned on BlendedMVS. For our experiments on DTU, we exclude DTU scenes from the training data of MVSFormer that overlap with the selected scenes mentioned in Sec. B.1 and then fine-tuned on BlendedMVS.

Algorithm 1: Optimizing on a single scene   
Data: $N$ input views $\{V_{i}^{train}\}_{i = 1}^{i = N}$ , ground-truth images $\{I_i\}_{i = 1}^{i = N}$ camera intrinsic $K$ , camera poses $\{P_i\}_{i = 1}^i$ Result: Optimized Gaussian parameters $\mathcal{G}$ Estimate view-consistent depths $\{D_i^{mvs}\}_{i = 1}^{i = N}$ for $\{V_{i}^{train}\}_{i = 1}^{i = N}$ by MVSFormer;   
Compute high consistency masks $\{M_i\}_{i = 1}^{i = N}$ based on reprojected errors of $\{D_i^{mvs}\}_{i = 1}^{i = N}$ , estimate monocular depths $\{D_i^{mono}\}_{i = 1}^{i = N}$ by DPT ;   
Merge masked depths into point clouds $\mathcal{P}$ and initialize $\mathcal{G}$ with $\mathcal{P}$ .   
Sample unseen views $\{V_{i}^{unseen}\}_{i = 1}^{i = M}$ randomly according to $\{V_{i}^{train}\}_{i = 1}^{i = N}$ .   
for it from 1 to num_*iter do   
if it % E $\neq 0$ then Choose a $V_{i}^{train}$ randomly ; Render image $\hat{I}_i$ and depth $\hat{D}_i$ for $V_{i}^{train}$ based on $\mathcal{G}$ by splatting ; $\mathcal{L}\gets L_{photo}(\hat{I}_i,I_i)$ . $\mathcal{L}\gets \mathcal{L} + L_{CS}(\hat{D}_i,D_i^{mvs},M_i)$ . $\mathcal{L}\gets \mathcal{L} + L_{mono}(\hat{D}_i,D_i^{mono})$ . else Choose a $V_{i}^{unseen}$ randomly ; Choose a $V_{j}^{train}$ randomly, compute appearance prior by $I_i' = fwd(I_j^{train},D_j^{mvs},P_j^{train},P_i^{unseen})$ . Render image $\hat{I}_i$ for $V_{i}^{unseen}$ based on $\mathcal{G}$ by splatting ; $\mathcal{L}\gets L_{fwd}(\hat{I}_i,\hat{I}_i')$ .   
end $\nabla_{\mathcal{G}}\mathcal{L}\leftarrow \frac{\partial\mathcal{L}}{\partial\mathcal{G}}$ .   
if IsRefinementIteration(it) then PruneAndDensify(G, $\nabla_{\mathcal{G}}\mathcal{L}$ ) ;   
end   
Update parameters: $\mathcal{G}\gets Adam(\mathcal{G},\nabla_{\mathcal{G}}\mathcal{L})$

Geometric Filter We utilize a geometric filter [49] to identify regions exhibiting high view consistency, followed by reprojecting the estimated depth $D ^ { m v s }$ to highlight these areas. Specifically, we project a reference view pixel $p _ { 1 }$ based on its depth $d _ { 1 }$ to pixel $p _ { i }$ in a source view $V _ { i }$ . Then we project $p _ { i }$ back to the reference view by $p _ { i }$ ’s depth $d _ { i }$ in source view’s $D _ { i } ^ { m v s }$ to get the reprojected coordinate $p _ { r e p r o j }$ and reprojected depth $d _ { r e p r o j }$ . We consider depth estimation $d _ { 1 }$ of $p _ { 1 }$ exhibits high-consistency with source view $V _ { i }$ , when it satisfies $| p _ { r e p r o j } - p _ { 1 } | < 1$ and $| d _ { r e p r o j } - d _ { 1 } | / d _ { 1 } < 0 . 0 1$ [49]. For the masks $\{ M _ { i } \}$ , we require the predicted depth to be highly consistent with at least two known viewpoints.

For the fusion of depth maps, We use the method mentioned in MVSNet [49] to merge depths into point clouds for the initialization of 3DGS. We down-sample the initial point cloud with a downsampling rate of 0.1 for memory conservation.

# B.5 Computational Time Costs

We test the computational time costs of our method on a single V100 GPU. The MVS depth estimation and filtering processes take approximately 0.57 seconds and 0.19 seconds per image for LLFF (res. 1/8) and DTU (res. 1/4), respectively. The time costs for depth maps fusion (3 views) are 2.9 seconds and 3.2 seconds per scene for LLFF (res. 1/8) and DTU (res. 1/4) datasets, respectively. Comparatively, the original COLMAP takes around 293 seconds and 83 seconds per scene for dense point cloud reconstruction on the LLFF and DTU datasets.