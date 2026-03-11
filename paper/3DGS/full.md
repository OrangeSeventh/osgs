# 3D Gaussian Splatting for Real-Time Radiance Field Rendering

BERNHARD KERBL∗, Inria, Université Côte d’Azur, France

GEORGIOS KOPANAS∗, Inria, Université Côte d’Azur, France

THOMAS LEIMKÜHLER, Max-Planck-Institut für Informatik, Germany

GEORGE DRETTAKIS, Inria, Université Côte d’Azur, France

![](images/dd5df89689907aa12b19694a401dc96109afe987272ebe70117938abb4e95368.jpg)

![](images/f5e2b8499fe23a02c2ce81e7a64ceac14b9e0b1368e8e30d0a912e267dd241b8.jpg)

![](images/05db77cfeace9e5aa791827e8dce678386902ef876368b7abb922b46ad08e75b.jpg)

![](images/100d2ee7433ecabca5f6fc8faa35c6203e7126f18c5972d847f220a29e646dd4.jpg)

![](images/751452f40f1821af45f66e8f7efba565987ee84bbf31e010f5e7760a349a84c7.jpg)

![](images/0b76f70d93653a56a4973086b100947bab13707e7084d54e47a57698454c1302.jpg)  
Fig. 1. Our method achieves real-time rendering of radiance fields with quality that equals the previous method with the best quality [Barron et al. 2022], while only requiring optimization times competitive with the fastest previous methods [Fridovich-Keil and Yu et al. 2022; Müller et al. 2022]. Key to this performance is a novel 3D Gaussian scene representation coupled with a real-time differentiable renderer, which offers significant speedup to both scene optimization and novel view synthesis. Note that for comparable training times to InstantNGP [Müller et al. 2022], we achieve similar quality to theirs; while this is the maximum quality they reach, by training for 51min we achieve state-of-the-art quality, even slightly better than Mip-NeRF360 [Barron et al. 2022].

Radiance Field methods have recently revolutionized novel-view synthesis of scenes captured with multiple photos or videos. However, achieving high visual quality still requires neural networks that are costly to train and render, while recent faster methods inevitably trade off speed for quality. For unbounded and complete scenes (rather than isolated objects) and 1080p resolution rendering, no current method can achieve real-time display rates. We introduce three key elements that allow us to achieve state-of-the-art visual quality while maintaining competitive training times and importantly allow high-quality real-time (≥ 30 fps) novel-view synthesis at 1080p resolution. First, starting from sparse points produced during camera calibration, we represent the scene with 3D Gaussians that preserve desirable properties of continuous volumetric radiance fields for scene optimization while avoiding unnecessary computation in empty space; Second, we perform interleaved optimization/density control of the 3D Gaussians, notably optimizing anisotropic covariance to achieve an accurate representation of the scene; Third, we develop a fast visibility-aware rendering algorithm that supports anisotropic splatting and both accelerates training and allows realtime rendering. We demonstrate state-of-the-art visual quality and real-time rendering on several established datasets.

CCS Concepts: • Computing methodologies Rendering; Point-based models; Rasterization; Machine learning approaches.

∗Both authors contributed equally to the paper.

Authors’ addresses: Bernhard Kerbl, bernhard.kerbl@inria.fr, Inria, Université Côte d’Azur, France; Georgios Kopanas, georgios.kopanas@inria.fr, Inria, Université Côte d’Azur, France; Thomas Leimkühler, thomas.leimkuehler@mpi-inf.mpg.de, Max-Planck-Institut für Informatik, Germany; George Drettakis, george.drettakis@inria.fr, Inria, Université Côte d’Azur, France.

Publication rights licensed to ACM. ACM acknowledges that this contribution was authored or co-authored by an employee, contractor or affiliate of a national government. As such, the Government retains a nonexclusive, royalty-free right to publish or reproduce this article, or to allow others to do so, for Government purposes only. $^ ©$ 2023 Copyright held by the owner/author(s). Publication rights licensed to ACM. 0730-0301/2023/8-ART1 $15.00 https://doi.org/10.1145/3592433

Additional Key Words and Phrases: novel view synthesis, radiance fields, 3D gaussians, real-time rendering

# ACM Reference Format:

Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, and George Drettakis. 2023. 3D Gaussian Splatting for Real-Time Radiance Field Rendering. ACM Trans. Graph. 42, 4, Article 1 (August 2023), 14 pages. https: //doi.org/10.1145/3592433

# 1 INTRODUCTION

Meshes and points are the most common 3D scene representations because they are explicit and are a good fit for fast GPU/CUDA-based rasterization. In contrast, recent Neural Radiance Field (NeRF) methods build on continuous scene representations, typically optimizing a Multi-Layer Perceptron (MLP) using volumetric ray-marching for novel-view synthesis of captured scenes. Similarly, the most efficient radiance field solutions to date build on continuous representations by interpolating values stored in, e.g., voxel [Fridovich-Keil and Yu et al. 2022] or hash [Müller et al. 2022] grids or points [Xu et al. 2022]. While the continuous nature of these methods helps optimization, the stochastic sampling required for rendering is costly and can result in noise. We introduce a new approach that combines the best of both worlds: our 3D Gaussian representation allows optimization with state-of-the-art (SOTA) visual quality and competitive training times, while our tile-based splatting solution ensures real-time rendering at SOTA quality for 1080p resolution on several previously published datasets [Barron et al. 2022; Hedman et al. 2018; Knapitsch et al. 2017] (see Fig. 1).

Our goal is to allow real-time rendering for scenes captured with multiple photos, and create the representations with optimization times as fast as the most efficient previous methods for typical real scenes. Recent methods achieve fast training [Fridovich-Keil

and Yu et al. 2022; Müller et al. 2022], but struggle to achieve the visual quality obtained by the current SOTA NeRF methods, i.e., Mip-NeRF360 [Barron et al. 2022], which requires up to 48 hours of training time. The fast – but lower-quality – radiance field methods can achieve interactive rendering times depending on the scene (10-15 frames per second), but fall short of real-time rendering at high resolution.

Our solution builds on three main components. We first introduce 3D Gaussians as a flexible and expressive scene representation. We start with the same input as previous NeRF-like methods, i.e., cameras calibrated with Structure-from-Motion (SfM) [Snavely et al. 2006] and initialize the set of 3D Gaussians with the sparse point cloud produced for free as part of the SfM process. In contrast to most point-based solutions that require Multi-View Stereo (MVS) data [Aliev et al. 2020; Kopanas et al. 2021; Rückert et al. 2022], we achieve high-quality results with only SfM points as input. Note that for the NeRF-synthetic dataset, our method achieves high quality even with random initialization. We show that 3D Gaussians are an excellent choice, since they are a differentiable volumetric representation, but they can also be rasterized very efficiently by projecting them to 2D, and applying standard $\alpha$ -blending, using an equivalent image formation model as NeRF. The second component of our method is optimization of the properties of the 3D Gaussians – 3D position, opacity $\alpha$ , anisotropic covariance, and spherical harmonic (SH) coefficients – interleaved with adaptive density control steps, where we add and occasionally remove 3D Gaussians during optimization. The optimization procedure produces a reasonably compact, unstructured, and precise representation of the scene (1-5 million Gaussians for all scenes tested). The third and final element of our method is our real-time rendering solution that uses fast GPU sorting algorithms and is inspired by tile-based rasterization, following recent work [Lassner and Zollhofer 2021]. However, thanks to our 3D Gaussian representation, we can perform anisotropic splatting that respects visibility ordering – thanks to sorting and $\alpha$ blending – and enable a fast and accurate backward pass by tracking the traversal of as many sorted splats as required.

To summarize, we provide the following contributions:

• The introduction of anisotropic 3D Gaussians as a high-quality, unstructured representation of radiance fields.   
• An optimization method of 3D Gaussian properties, interleaved with adaptive density control that creates high-quality representations for captured scenes.   
• A fast, differentiable rendering approach for the GPU, which is visibility-aware, allows anisotropic splatting and fast backpropagation to achieve high-quality novel view synthesis.

Our results on previously published datasets show that we can optimize our 3D Gaussians from multi-view captures and achieve equal or better quality than the best quality previous implicit radiance field approaches. We also can achieve training speeds and quality similar to the fastest methods and importantly provide the first real-time rendering with high quality for novel-view synthesis.

# 2 RELATED WORK

We first briefly overview traditional reconstruction, then discuss point-based rendering and radiance field work, discussing their

similarity; radiance fields are a vast area, so we focus only on directly related work. For complete coverage of the field, please see the excellent recent surveys [Tewari et al. 2022; Xie et al. 2022].

# 2.1 Traditional Scene Reconstruction and Rendering

The first novel-view synthesis approaches were based on light fields, first densely sampled [Gortler et al. 1996; Levoy and Hanrahan 1996] then allowing unstructured capture [Buehler et al. 2001]. The advent of Structure-from-Motion (SfM) [Snavely et al. 2006] enabled an entire new domain where a collection of photos could be used to synthesize novel views. SfM estimates a sparse point cloud during camera calibration, that was initially used for simple visualization of 3D space. Subsequent multi-view stereo (MVS) produced impressive full 3D reconstruction algorithms over the years [Goesele et al. 2007], enabling the development of several view synthesis algorithms [Chaurasia et al. 2013; Eisemann et al. 2008; Hedman et al. 2018; Kopanas et al. 2021]. All these methods re-project and blend the input images into the novel view camera, and use the geometry to guide this re-projection. These methods produced excellent results in many cases, but typically cannot completely recover from unreconstructed regions, or from “over-reconstruction”, when MVS generates inexistent geometry. Recent neural rendering algorithms [Tewari et al. 2022] vastly reduce such artifacts and avoid the overwhelming cost of storing all input images on the GPU, outperforming these methods on most fronts.

# 2.2 Neural Rendering and Radiance Fields

Deep learning techniques were adopted early for novel-view synthesis [Flynn et al. 2016; Zhou et al. 2016]; CNNs were used to estimate blending weights [Hedman et al. 2018], or for texture-space solutions [Riegler and Koltun 2020; Thies et al. 2019]. The use of MVS-based geometry is a major drawback of most of these methods; in addition, the use of CNNs for final rendering frequently results in temporal flickering.

Volumetric representations for novel-view synthesis were initiated by Soft3D [Penner and Zhang 2017]; deep-learning techniques coupled with volumetric ray-marching were subsequently proposed [Henzler et al. 2019; Sitzmann et al. 2019] building on a continuous differentiable density field to represent geometry. Rendering using volumetric ray-marching has a significant cost due to the large number of samples required to query the volume. Neural Radiance Fields (NeRFs) [Mildenhall et al. 2020] introduced importance sampling and positional encoding to improve quality, but used a large Multi-Layer Perceptron negatively affecting speed. The success of NeRF has resulted in an explosion of follow-up methods that address quality and speed, often by introducing regularization strategies; the current state-of-the-art in image quality for novel-view synthesis is Mip-NeRF360 [Barron et al. 2022]. While the rendering quality is outstanding, training and rendering times remain extremely high; we are able to equal or in some cases surpass this quality while providing fast training and real-time rendering.

The most recent methods have focused on faster training and/or rendering mostly by exploiting three design choices: the use of spatial data structures to store (neural) features that are subsequently interpolated during volumetric ray-marching, different encodings,

and MLP capacity. Such methods include different variants of space discretization [Chen et al. 2022b,a; Fridovich-Keil and Yu et al. 2022; Garbin et al. 2021; Hedman et al. 2021; Reiser et al. 2021; Takikawa et al. 2021; Wu et al. 2022; Yu et al. 2021], codebooks [Takikawa et al. 2022], and encodings such as hash tables [Müller et al. 2022], allowing the use of a smaller MLP or foregoing neural networks completely [Fridovich-Keil and Yu et al. 2022; Sun et al. 2022].

Most notable of these methods are InstantNGP [Müller et al. 2022] which uses a hash grid and an occupancy grid to accelerate computation and a smaller MLP to represent density and appearance; and Plenoxels [Fridovich-Keil and Yu et al. 2022] that use a sparse voxel grid to interpolate a continuous density field, and are able to forgo neural networks altogether. Both rely on Spherical Harmonics: the former to represent directional effects directly, the latter to encode its inputs to the color network. While both provide outstanding results, these methods can still struggle to represent empty space effectively, depending in part on the scene/capture type. In addition, image quality is limited in large part by the choice of the structured grids used for acceleration, and rendering speed is hindered by the need to query many samples for a given ray-marching step. The unstructured, explicit GPU-friendly 3D Gaussians we use achieve faster rendering speed and better quality without neural components.

# 2.3 Point-Based Rendering and Radiance Fields

Point-based methods efficiently render disconnected and unstructured geometry samples (i.e., point clouds) [Gross and Pfister 2011]. In its simplest form, point sample rendering [Grossman and Dally 1998] rasterizes an unstructured set of points with a fixed size, for which it may exploit natively supported point types of graphics APIs [Sainz and Pajarola 2004] or parallel software rasterization on the GPU [Laine and Karras 2011; Schütz et al. 2022]. While true to the underlying data, point sample rendering suffers from holes, causes aliasing, and is strictly discontinuous. Seminal work on high-quality point-based rendering addresses these issues by “splatting” point primitives with an extent larger than a pixel, e.g., circular or elliptic discs, ellipsoids, or surfels [Botsch et al. 2005; Pfister et al. 2000; Ren et al. 2002; Zwicker et al. 2001b].

There has been recent interest in differentiable point-based rendering techniques [Wiles et al. 2020; Yifan et al. 2019]. Points have been augmented with neural features and rendered using a CNN [Aliev et al. 2020; Rückert et al. 2022] resulting in fast or even real-time view synthesis; however they still depend on MVS for the initial geometry, and as such inherit its artifacts, most notably over- or under-reconstruction in hard cases such as featureless/shiny areas or thin structures.

Point-based $\alpha$ -blending and NeRF-style volumetric rendering share essentially the same image formation model. Specifically, the color $C$ is given by volumetric rendering along a ray:

$$
C = \sum_ {i = 1} ^ {N} T _ {i} (1 - \exp (- \sigma_ {i} \delta_ {i})) \mathbf {c} _ {i} \quad \text {w i t h} \quad T _ {i} = \exp \left(- \sum_ {j = 1} ^ {i - 1} \sigma_ {j} \delta_ {j}\right), \tag {1}
$$

where samples of density $\sigma$ , transmittance $T$ , and color c are taken along the ray with intervals $\delta _ { i }$ . This can be re-written as

$$
C = \sum_ {i = 1} ^ {N} T _ {i} \alpha_ {i} \mathbf {c} _ {i}, \tag {2}
$$

with

$$
\alpha_ {i} = (1 - \exp (- \sigma_ {i} \delta_ {i})) \text {a n d} T _ {i} = \prod_ {j = 1} ^ {i - 1} (1 - \alpha_ {i}).
$$

A typical neural point-based approach (e.g., [Kopanas et al. 2022, 2021]) computes the color $C$ of a pixel by blending $N$ ordered points overlapping the pixel:

$$
C = \sum_ {i \in \mathcal {N}} c _ {i} \alpha_ {i} \prod_ {j = 1} ^ {i - 1} (1 - \alpha_ {j}), \tag {3}
$$

where $\mathbf { c } _ { i }$ is the color of each point and $\alpha _ { i }$ is given by evaluating a 2D Gaussian with covariance $\Sigma$ [Yifan et al. 2019] multiplied with a learned per-point opacity.

From Eq. 2 and Eq. 3, we can clearly see that the image formation model is the same. However, the rendering algorithm is very different. NeRFs are a continuous representation implicitly representing empty/occupied space; expensive random sampling is required to find the samples in Eq. 2 with consequent noise and computational expense. In contrast, points are an unstructured, discrete representation that is flexible enough to allow creation, destruction, and displacement of geometry similar to NeRF. This is achieved by optimizing opacity and positions, as shown by previous work [Kopanas et al. 2021], while avoiding the shortcomings of a full volumetric representation.

Pulsar [Lassner and Zollhofer 2021] achieves fast sphere rasterization which inspired our tile-based and sorting renderer. However, given the analysis above, we want to maintain (approximate) conventional $\alpha$ -blending on sorted splats to have the advantages of volumetric representations: Our rasterization respects visibility order in contrast to their order-independent method. In addition, we backpropagate gradients on all splats in a pixel and rasterize anisotropic splats. These elements all contribute to the high visual quality of our results (see Sec. 7.3). In addition, previous methods mentioned above also use CNNs for rendering, which results in temporal instability. Nonetheless, the rendering speed of Pulsar [Lassner and Zollhofer 2021] and ADOP [Rückert et al. 2022] served as motivation to develop our fast rendering solution.

While focusing on specular effects, the diffuse point-based rendering track of Neural Point Catacaustics [Kopanas et al. 2022] overcomes this temporal instability by using an MLP, but still required MVS geometry as input. The most recent method [Zhang et al. 2022] in this category does not require MVS, and also uses SH for directions; however, it can only handle scenes of one object and needs masks for initialization. While fast for small resolutions and low point counts, it is unclear how it can scale to scenes of typical datasets [Barron et al. 2022; Hedman et al. 2018; Knapitsch et al. 2017]. We use 3D Gaussians for a more flexible scene representation, avoiding the need for MVS geometry and achieving real-time rendering thanks to our tile-based rendering algorithm for the projected Gaussians.

A recent approach [Xu et al. 2022] uses points to represent a radiance field with a radial basis function approach. They employ point pruning and densification techniques during optimization, but use volumetric ray-marching and cannot achieve real-time display rates.

In the domain of human performance capture, 3D Gaussians have been used to represent captured human bodies [Rhodin et al. 2015; Stoll et al. 2011]; more recently they have been used with volumetric ray-marching for vision tasks [Wang et al. 2023]. Neural volumetric primitives have been proposed in a similar context [Lombardi et al. 2021]. While these methods inspired the choice of 3D Gaussians as our scene representation, they focus on the specific case of reconstructing and rendering a single isolated object (a human body or face), resulting in scenes with small depth complexity. In contrast, our optimization of anisotropic covariance, our interleaved optimization/density control, and efficient depth sorting for rendering allow us to handle complete, complex scenes including background, both indoors and outdoors and with large depth complexity.

# 3 OVERVIEW

The input to our method is a set of images of a static scene, together with the corresponding cameras calibrated by SfM [Schönberger and Frahm 2016] which produces a sparse point cloud as a sideeffect. From these points we create a set of 3D Gaussians (Sec. 4), defined by a position (mean), covariance matrix and opacity $\alpha$ , that allows a very flexible optimization regime. This results in a reasonably compact representation of the 3D scene, in part because highly anisotropic volumetric splats can be used to represent fine structures compactly. The directional appearance component (color) of the radiance field is represented via spherical harmonics (SH), following standard practice [Fridovich-Keil and Yu et al. 2022; Müller et al. 2022]. Our algorithm proceeds to create the radiance field representation (Sec. 5) via a sequence of optimization steps of 3D Gaussian parameters, i.e., position, covariance, $\alpha$ and SH coefficients interleaved with operations for adaptive control of the Gaussian density. The key to the efficiency of our method is our tile-based rasterizer (Sec. 6) that allows $\alpha$ -blending of anisotropic splats, respecting visibility order thanks to fast sorting. Out fast rasterizer also includes a fast backward pass by tracking accumulated $\alpha$ values, without a limit on the number of Gaussians that can receive gradients. The overview of our method is illustrated in Fig. 2.

# 4 DIFFERENTIABLE 3D GAUSSIAN SPLATTING

Our goal is to optimize a scene representation that allows highquality novel view synthesis, starting from a sparse set of (SfM) points without normals. To do this, we need a primitive that inherits the properties of differentiable volumetric representations, while at the same time being unstructured and explicit to allow very fast rendering. We choose 3D Gaussians, which are differentiable and can be easily projected to 2D splats allowing fast $\alpha$ -blending for rendering.

Our representation has similarities to previous methods that use 2D points [Kopanas et al. 2021; Yifan et al. 2019] and assume each point is a small planar circle with a normal. Given the extreme sparsity of SfM points it is very hard to estimate normals. Similarly,

optimizing very noisy normals from such an estimation would be very challenging. Instead, we model the geometry as a set of 3D Gaussians that do not require normals. Our Gaussians are defined by a full 3D covariance matrix $\Sigma$ defined in world space [Zwicker et al. 2001a] centered at point (mean) $\mu { \mathrm { : } }$

$$
G (x) = e ^ {- \frac {1}{2} (x) ^ {T} \Sigma^ {- 1} (x)} \tag {4}
$$

. This Gaussian is multiplied by $\alpha$ in our blending process.

However, we need to project our 3D Gaussians to 2D for rendering. Zwicker et al. [2001a] demonstrate how to do this projection to image space. Given a viewing transformation ?? the covariance matrix $\Sigma ^ { \prime }$ in camera coordinates is given as follows:

$$
\Sigma^ {\prime} = J W \Sigma W ^ {T} J ^ {T} \tag {5}
$$

where $J$ is the Jacobian of the affine approximation of the projective transformation. Zwicker et al. [2001a] also show that if we skip the third row and column of $\Sigma ^ { \prime }$ , we obtain a $2 { \times } 2$ variance matrix with the same structure and properties as if we would start from planar points with normals, as in previous work [Kopanas et al. 2021].

An obvious approach would be to directly optimize the covariance matrix Σ to obtain 3D Gaussians that represent the radiance field. However, covariance matrices have physical meaning only when they are positive semi-definite. For our optimization of all our parameters, we use gradient descent that cannot be easily constrained to produce such valid matrices, and update steps and gradients can very easily create invalid covariance matrices.

As a result, we opted for a more intuitive, yet equivalently expressive representation for optimization. The covariance matrix $\Sigma$ of a 3D Gaussian is analogous to describing the configuration of an ellipsoid. Given a scaling matrix $S$ and rotation matrix $R _ { : }$ , we can find the corresponding $\Sigma$ :

$$
\Sigma = R S S ^ {T} R ^ {T} \tag {6}
$$

To allow independent optimization of both factors, we store them separately: a 3D vector ?? for scaling and a quaternion $q$ to represent rotation. These can be trivially converted to their respective matrices and combined, making sure to normalize $q$ to obtain a valid unit quaternion.

To avoid significant overhead due to automatic differentiation during training, we derive the gradients for all parameters explicitly. Details of the exact derivative computations are in appendix A.

This representation of anisotropic covariance – suitable for optimization – allows us to optimize 3D Gaussians to adapt to the geometry of different shapes in captured scenes, resulting in a fairly compact representation. Fig. 3 illustrates such cases.

# 5 OPTIMIZATION WITH ADAPTIVE DENSITY CONTROL OF 3D GAUSSIANS

The core of our approach is the optimization step, which creates a dense set of 3D Gaussians accurately representing the scene for free-view synthesis. In addition to positions $\mathcal { P }$ , ??, and covariance Σ, we also optimize SH coefficients representing color ?? of each Gaussian to correctly capture the view-dependent appearance of the scene. The optimization of these parameters is interleaved with steps that control the density of the Gaussians to better represent the scene.

![](images/3ffd084444f013b0a04572f17418be26e8478debd0993078920386e6864a2b4d.jpg)  
Fig. 2. Optimization starts with the sparse SfM point cloud and creates a set of 3D Gaussians. We then optimize and adaptively control the density of this set of Gaussians. During optimization we use our fast tile-based renderer, allowing competitive training times compared to SOTA fast radiance field methods. Once trained, our renderer allows real-time navigation for a wide variety of scenes.

![](images/cc155d9c4fa026ca0146cc25b347f256de1595404e422856371e2b5218744048.jpg)

![](images/dedc68d434b0a9dc8026626e0b116c6e228c2c22a741beb0c1495bd062064c3b.jpg)

![](images/f50229f5a377d5ec060d3f50babc7ff94e5f9f734b3f4eddcb9a86f81b5ffe10.jpg)  
Fig. 3. We visualize the 3D Gaussians after optimization by shrinking them $6 0 \%$ (far right). This clearly shows the anisotropic shapes of the 3D Gaussians that compactly represent complex geometry after optimization. Left the actual rendered image.

# 5.1 Optimization

The optimization is based on successive iterations of rendering and comparing the resulting image to the training views in the captured dataset. Inevitably, geometry may be incorrectly placed due to the ambiguities of 3D to 2D projection. Our optimization thus needs to be able to create geometry and also destroy or move geometry if it has been incorrectly positioned. The quality of the parameters of the covariances of the 3D Gaussians is critical for the compactness of the representation since large homogeneous areas can be captured with a small number of large anisotropic Gaussians.

We use Stochastic Gradient Descent techniques for optimization, taking full advantage of standard GPU-accelerated frameworks, and the ability to add custom CUDA kernels for some operations, following recent best practice [Fridovich-Keil and Yu et al. 2022; Sun et al. 2022]. In particular, our fast rasterization (see Sec. 6) is critical in the efficiency of our optimization, since it is the main computational bottleneck of the optimization.

We use a sigmoid activation function for $\alpha$ to constrain it in the $[ 0 - 1 )$ range and obtain smooth gradients, and an exponential activation function for the scale of the covariance for similar reasons.

We estimate the initial covariance matrix as an isotropic Gaussian with axes equal to the mean of the distance to the closest three points. We use a standard exponential decay scheduling technique similar to Plenoxels [Fridovich-Keil and Yu et al. 2022], but for positions only. The loss function is $\mathcal { L } _ { 1 }$ combined with a D-SSIM term:

$$
\mathcal {L} = (1 - \lambda) \mathcal {L} _ {1} + \lambda \mathcal {L} _ {\mathrm {D} - \mathrm {S S I M}} \tag {7}
$$

We use $\lambda = 0 . 2$ in all our tests. We provide details of the learning schedule and other elements in Sec. 7.1.

# 5.2 Adaptive Control of Gaussians

We start with the initial set of sparse points from SfM and then apply our method to adaptively control the number of Gaussians and their density over unit volume1, allowing us to go from an initial sparse set of Gaussians to a denser set that better represents the scene, and with correct parameters. After optimization warm-up (see Sec. 7.1), we densify every 100 iterations and remove any Gaussians that are essentially transparent, i.e., with $\alpha$ less than a threshold $\epsilon _ { \alpha }$ .

Our adaptive control of the Gaussians needs to populate empty areas. It focuses on regions with missing geometric features (“underreconstruction”), but also in regions where Gaussians cover large areas in the scene (which often correspond to “over-reconstruction”). We observe that both have large view-space positional gradients. Intuitively, this is likely because they correspond to regions that are not yet well reconstructed, and the optimization tries to move the Gaussians to correct this.

Since both cases are good candidates for densification, we densify Gaussians with an average magnitude of view-space position gradients above a threshold $\tau _ { \mathrm { p o s } }$ , which we set to 0.0002 in our tests.

We next present details of this process, illustrated in Fig. 4.

For small Gaussians that are in under-reconstructed regions, we need to cover the new geometry that must be created. For this, it is preferable to clone the Gaussians, by simply creating a copy of the same size, and moving it in the direction of the positional gradient.

On the other hand, large Gaussians in regions with high variance need to be split into smaller Gaussians. We replace such Gaussians by two new ones, and divide their scale by a factor of $\phi = 1 . 6$ which we determined experimentally. We also initialize their position by using the original 3D Gaussian as a PDF for sampling.

In the first case we detect and treat the need for increasing both the total volume of the system and the number of Gaussians, while in the second case we conserve total volume but increase the number of Gaussians. Similar to other volumetric representations, our optimization can get stuck with floaters close to the input cameras; in our case this may result in an unjustified increase in the Gaussian density. An effective way to moderate the increase in the number of Gaussians is to set the $\alpha$ value close to zero every $N = 3 0 0 0$

![](images/0caa909e70aa9709ef59efb0c01e5dd805933851622c2fecee6db7aa82bfba28.jpg)  
Fig. 4. Our adaptive Gaussian densification scheme. Top row (underreconstruction): When small-scale geometry (black outline) is insufficiently covered, we clone the respective Gaussian. Bottom row (over-reconstruction): If small-scale geometry is represented by one large splat, we split it in two.

iterations. The optimization then increases the $\alpha$ for the Gaussians where this is needed while allowing our culling approach to remove Gaussians with $\alpha$ less than $\epsilon _ { \alpha }$ as described above. Gaussians may shrink or grow and considerably overlap with others, but we periodically remove Gaussians that are very large in worldspace and those that have a big footprint in viewspace. This strategy results in overall good control over the total number of Gaussians. The Gaussians in our model remain primitives in Euclidean space at all times; unlike other methods [Barron et al. 2022; Fridovich-Keil and Yu et al. 2022], we do not require space compaction, warping or projection strategies for distant or large Gaussians.

# 6 FAST DIFFERENTIABLE RASTERIZER FOR GAUSSIANS

Our goals are to have fast overall rendering and fast sorting to allow approximate $\alpha$ -blending – including for anisotropic splats – and to avoid hard limits on the number of splats that can receive gradients that exist in previous work [Lassner and Zollhofer 2021].

To achieve these goals, we design a tile-based rasterizer for Gaussian splats inspired by recent software rasterization approaches [Lassner and Zollhofer 2021] to pre-sort primitives for an entire image at a time, avoiding the expense of sorting per pixel that hindered previous $\alpha$ -blending solutions [Kopanas et al. 2022, 2021]. Our fast rasterizer allows efficient backpropagation over an arbitrary number of blended Gaussians with low additional memory consumption, requiring only a constant overhead per pixel. Our rasterization pipeline is fully differentiable, and given the projection to 2D (Sec. 4) can rasterize anisotropic splats similar to previous 2D splatting methods [Kopanas et al. 2021].

Our method starts by splitting the screen into $1 6 \times 1 6$ tiles, and then proceeds to cull 3D Gaussians against the view frustum and each tile. Specifically, we only keep Gaussians with a $9 9 \%$ confidence interval intersecting the view frustum. Additionally, we use a guard band to trivially reject Gaussians at extreme positions (i.e., those with means close to the near plane and far outside the view frustum), since computing their projected 2D covariance would be unstable. We then instantiate each Gaussian according to the

number of tiles they overlap and assign each instance a key that combines view space depth and tile ID. We then sort Gaussians based on these keys using a single fast GPU Radix sort [Merrill and Grimshaw 2010]. Note that there is no additional per-pixel ordering of points, and blending is performed based on this initial sorting. As a consequence, our $\alpha$ -blending can be approximate in some configurations. However, these approximations become negligible as splats approach the size of individual pixels. We found that this choice greatly enhances training and rendering performance without producing visible artifacts in converged scenes.

After sorting Gaussians, we produce a list for each tile by identifying the first and last depth-sorted entry that splats to a given tile. For rasterization, we launch one thread block for each tile. Each block first collaboratively loads packets of Gaussians into shared memory and then, for a given pixel, accumulates color and $\alpha$ values by traversing the lists front-to-back, thus maximizing the gain in parallelism both for data loading/sharing and processing. When we reach a target saturation of $\alpha$ in a pixel, the corresponding thread stops. At regular intervals, threads in a tile are queried and the processing of the entire tile terminates when all pixels have saturated (i.e., $\alpha$ goes to 1). Details of sorting and a high-level overview of the overall rasterization approach are given in Appendix C.

During rasterization, the saturation of $\alpha$ is the only stopping criterion. In contrast to previous work, we do not limit the number of blended primitives that receive gradient updates. We enforce this property to allow our approach to handle scenes with an arbitrary, varying depth complexity and accurately learn them, without having to resort to scene-specific hyperparameter tuning. During the backward pass, we must therefore recover the full sequence of blended points per-pixel in the forward pass. One solution would be to store arbitrarily long lists of blended points per-pixel in global memory [Kopanas et al. 2021]. To avoid the implied dynamic memory management overhead, we instead choose to traverse the pertile lists again; we can reuse the sorted array of Gaussians and tile ranges from the forward pass. To facilitate gradient computation, we now traverse them back-to-front.

The traversal starts from the last point that affected any pixel in the tile, and loading of points into shared memory again happens collaboratively. Additionally, each pixel will only start (expensive) overlap testing and processing of points if their depth is lower than or equal to the depth of the last point that contributed to its color during the forward pass. Computation of the gradients described in Sec. 4 requires the accumulated opacity values at each step during the original blending process. Rather than trasversing an explicit list of progressively shrinking opacities in the backward pass, we can recover these intermediate opacities by storing only the total accumulated opacity at the end of the forward pass. Specifically, each point stores the final accumulated opacity $\alpha$ in the forward process; we divide this by each point’s $\alpha$ in our back-to-front traversal to obtain the required coefficients for gradient computation.

# 7 IMPLEMENTATION, RESULTS AND EVALUATION

We next discuss some details of implementation, present results and the evaluation of our algorithm compared to previous work and ablation studies.

![](images/d9116e3c4130ceb2bed437ec4cc9c14f574acfc102acb4e84dc8e13361c52bff.jpg)  
Ground Truth

![](images/571638d2bd3bb2ce9d46bb7316708107c1ba6659f968b6f875cfc73be866035f.jpg)  
Ours

![](images/8dd7c5e268353f3686bff9d785d48eb31e30ab36c37d11669749a0217352d95b.jpg)  
Mip-NeRF360

![](images/eb3a3337532f435eb197a7c0889f739bafd7a6e732e2f24cb0ee66d2a4f7e076.jpg)  
InstantNGP

![](images/b513d8d05ff1ce98a7e18481149d7631a45d51b6e27aa1c5d09739990e940768.jpg)  
Plenoxels

![](images/cb7ccc1f53b0f38b43df87fc73531c9a295912a30c6f838ba3869e7577f12b76.jpg)

![](images/cf6bd80ae82cb0a496f63c3f908ea521525cfdc56157340cb46fd3c071df7316.jpg)

![](images/a9b1639faa72d2be8c6064792ba68f5d66f0eb7aee344f860750c77a04fae015.jpg)

![](images/2f7e8f648bf93eb61de660d57a68aa40469bbc5fecefe67bd8993102566fd3ca.jpg)

![](images/85d200b3ebd8a98d09878d39113386f424fff43f5411b10219c4109cd2f44994.jpg)

![](images/bdb6dee77b799182a5deb52f5ace7040785ca0583eb3d9d8637849568aceb5b3.jpg)

![](images/141531d21983702aa2c69c874fa71d9774765a96cfc16b4fafc1cf2842922c73.jpg)

![](images/34217c2a6b95c6ae141243c39fb2166d0de12bb172a0117abb3a82d4e2173770.jpg)

![](images/008a6a1a274739a1b1748b7a78e99681058e93849bbfe4e7c5f722bc938cb49d.jpg)

![](images/5b8066b16c14d55545a39d6de3774b041d52305106f1a50c90a3b5bcd99dd5da.jpg)

![](images/d1da3b34226a98e5f1730c390e1dac58abc3d3014935e240a1c81bf5acb45c4f.jpg)

![](images/c6fb17e068dea00be802bda36c4561e478a0a5d27f20b95bca83bbec704796be.jpg)

![](images/636029988b1474df17c218cc0afadff999fcf2bdd5108fbe616941d09e1fc895.jpg)

![](images/2f509b4b024931542a4361e7ad64bdee9c4d3dba2fa69ed0336e71de1b64bd48.jpg)

![](images/5b7521f2f2cac8feedcac627504b83f7aaeda8c3f26cbac05e1f5a66d65a38f4.jpg)

![](images/54e00dfb248ecf06b725b341272bdcc1a5ad4eb1a410cc2f2d28be6d58debeeb.jpg)

![](images/2490465a117898e8604b1c5f4aef5597a3b8e59ab15f561749ea0b62269c0d0d.jpg)

![](images/b8092fd73b818a9b0f324fb863d2f11d6ef75d60231c9303522d67f5029604d4.jpg)

![](images/e49638190aaa9074b7f6a05f41d45b7d509ad79969858730739353fd2d66903e.jpg)

![](images/9c91c21ba808818e78a53e7ccf0a26e33c051e52f97c2b5689b2bcf981fe83b3.jpg)

![](images/17c95febe6e14957b5255dd180f6fafa8075910c4de15cd0e1a9a4caac34d622.jpg)

![](images/2514b8589595cdc0aeafbe400d3f5fc0256bcc3576a6f5ee06f90d4f69ac3ed5.jpg)

![](images/91546c85412b17c1fbe3d4b0923186046e6ab3db47960e58267f1e0a07de3f6a.jpg)

![](images/44dfc166c21baf6278e2b38a4d31d5a84a359d11de858923310f93bab9f0a6ce.jpg)

![](images/dc848c5d77ba040d01085348d4a8df9c2886af5166a2dcca1cbeea945c52cf8e.jpg)

![](images/10bf3ee14afbb55d74891bfd8488cee0ee396fb1066c3a49207f8e10e225cd7d.jpg)

![](images/dd77c0e8967e7dfb1d69c7ce1d7b4e80f3b0c528a40b07b1289d435f2b6c42be.jpg)

![](images/d1121f36a3ac89830468753a55ecf565f19fa36a6aa6d5894e803d5cb75e5406.jpg)

![](images/3e7c5ce887906110db9fda42472fdc23b0a83cef22554c89df7f4088631c9bb4.jpg)

![](images/e46ee8b456fbfe707506cc53f5b30e629892039471159e464502c152d9b16a8d.jpg)

![](images/fab37a7bf6369fb78a5304c3449f6971f253e77ddc28d1116d9dc73329272192.jpg)

![](images/82fa69ebcfde3beae6a727746f467bf4f07d27b18e5c521375aedc537683c508.jpg)

![](images/dde0a2c35ce0a33ce6f6d1d2c6a11c6d602008b8f34a3d00fbf82237aecf8539.jpg)

![](images/8fa533dc7c0d8c4c0fadf1bb4466ec51dbe4b7acd86077355e249e8650e25c21.jpg)

![](images/96034d13d2d6f60550360143012c77807572e1f402fabe5f11cde35b9eb8cb46.jpg)

![](images/1974cdfa6367b98d66faf1dd0052e28dc4a79c2cabe8be74461f9574ec555df6.jpg)

![](images/88f861cbe6aa50df9b0a049f40efd1e24d4022e7e414722c9ffe340c23a1da51.jpg)

![](images/e6a68460ffbbcfa0d318d23f548f30e50f0f97a0a82e68ff94a3d0773e22b772.jpg)

![](images/119ebb088ac5a9d9a8f999b0c78584992415636696f682ebaac810bc2731eb99.jpg)

![](images/a07ce8f9dac332628f066713935eac19eb7c0a8af88858539c6fe843cacf1083.jpg)  
Fig. 5. We show comparisons of ours to previous methods and the corresponding ground truth images from held-out test views. The scenes are, from the top down: Bicycle, Garden, Stump, Counter and Room from the Mip-NeRF360 dataset; Playroom, DrJohnson from the Deep Blending dataset [Hedman et al. 2018] and Truck and Train from Tanks&Temples. Non-obvious differences in quality highlighted by arrows/insets.

Table 1. Quantitative evaluation of our method compared to previous work, computed over three datasets. Results marked with dagger $^ \dagger$ have been directly adopted from the original paper, all others were obtained in our own experiments.   

<table><tr><td rowspan="2">Dataset Method|Metric</td><td colspan="6">Mip-NeRF360</td><td colspan="6">Tanks&amp;Temples</td><td colspan="6">Deep Blending</td></tr><tr><td>SSIM↑</td><td>PSNR↑</td><td>LPIPS↓</td><td>Train</td><td>FPS</td><td>Mem</td><td>SSIM↑</td><td>PSNR↑</td><td>LPIPS↓</td><td>Train</td><td>FPS</td><td>Mem</td><td>SSIM↑</td><td>PSNR↑</td><td>LPIPS↓</td><td>Train</td><td>FPS</td><td>Mem</td></tr><tr><td>Plenoxels</td><td>0.626</td><td>23.08</td><td>0.463</td><td>25m49s</td><td>6.79</td><td>2.1GB</td><td>0.719</td><td>21.08</td><td>0.379</td><td>25m5s</td><td>13.0</td><td>2.3GB</td><td>0.795</td><td>23.06</td><td>0.510</td><td>27m49s</td><td>11.2</td><td>2.7GB</td></tr><tr><td>INGP-Base</td><td>0.671</td><td>25.30</td><td>0.371</td><td>5m37s</td><td>11.7</td><td>13MB</td><td>0.723</td><td>21.72</td><td>0.330</td><td>5m26s</td><td>17.1</td><td>13MB</td><td>0.797</td><td>23.62</td><td>0.423</td><td>6m31s</td><td>3.26</td><td>13MB</td></tr><tr><td>INGP-Big</td><td>0.699</td><td>25.59</td><td>0.331</td><td>7m30s</td><td>9.43</td><td>48MB</td><td>0.745</td><td>21.92</td><td>0.305</td><td>6m59s</td><td>14.4</td><td>48MB</td><td>0.817</td><td>24.96</td><td>0.390</td><td>8m</td><td>2.79</td><td>48MB</td></tr><tr><td>M-NeRF360</td><td>0.792↑</td><td>27.69↑</td><td>0.237↑</td><td>48h</td><td>0.06</td><td>8.6MB</td><td>0.759</td><td>22.22</td><td>0.257</td><td>48h</td><td>0.14</td><td>8.6MB</td><td>0.901</td><td>29.40</td><td>0.245</td><td>48h</td><td>0.09</td><td>8.6MB</td></tr><tr><td>Ours-7K</td><td>0.770</td><td>25.60</td><td>0.279</td><td>6m25s</td><td>160</td><td>523MB</td><td>0.767</td><td>21.20</td><td>0.280</td><td>6m55s</td><td>197</td><td>270MB</td><td>0.875</td><td>27.78</td><td>0.317</td><td>4m35s</td><td>172</td><td>386MB</td></tr><tr><td>Ours-30K</td><td>0.815</td><td>27.21</td><td>0.214</td><td>41m33s</td><td>134</td><td>734MB</td><td>0.841</td><td>23.14</td><td>0.183</td><td>26m54s</td><td>154</td><td>411MB</td><td>0.903</td><td>29.41</td><td>0.243</td><td>36m2s</td><td>137</td><td>676MB</td></tr></table>

![](images/f3fbcced9632c4b8ad20d7453b036cb1451edd77b8b288554befc502a0a22a78.jpg)

![](images/c3cf80b6bd4f58b0621cc28e062c79ac5e8ec456de79b8500ecef99cd781b691.jpg)

![](images/617a5eac508990e0fc7d268d16f92bfba20ba50e2e7f21fe4aadc07fc9ef9e2a.jpg)

![](images/b36f106248c3717e930af6f925296c063785edf3a999517ad991fc16ad64a340.jpg)  
Fig. 6. For some scenes (above) we can see that even at 7K iterations $( \sim 5 \mathsf { m i n }$ for this scene), our method has captured the train quite well. At 30K iterations $( \sim 3 5 \mathsf { m i n } )$ the background artifacts have been reduced significantly. For other scenes (below), the difference is barely visible; 7K iterations $( \sim 8 \mathsf { m i n } )$ is already very high quality.

Table 2. PSNR scores for Synthetic NeRF, we start with 100K randomly initialized points. Competing metrics extracted from respective papers.   

<table><tr><td></td><td>Mic</td><td>Chair</td><td>Ship</td><td>Materials</td><td>Lego</td><td>Drums</td><td>Ficus</td><td>Hotdog</td><td>Avg.</td></tr><tr><td>Plenoxels</td><td>33.26</td><td>33.98</td><td>29.62</td><td>29.14</td><td>34.10</td><td>25.35</td><td>31.83</td><td>36.81</td><td>31.76</td></tr><tr><td>INGP-Base</td><td>36.22</td><td>35.00</td><td>31.10</td><td>29.78</td><td>36.39</td><td>26.02</td><td>33.51</td><td>37.40</td><td>33.18</td></tr><tr><td>Mip-NeRF</td><td>36.51</td><td>35.14</td><td>30.41</td><td>30.71</td><td>35.70</td><td>25.48</td><td>33.29</td><td>37.48</td><td>33.09</td></tr><tr><td>Point-NeRF</td><td>35.95</td><td>35.40</td><td>30.97</td><td>29.61</td><td>35.04</td><td>26.06</td><td>36.13</td><td>37.30</td><td>33.30</td></tr><tr><td>Ours-30K</td><td>35.36</td><td>35.83</td><td>30.80</td><td>30.00</td><td>35.78</td><td>26.15</td><td>34.87</td><td>37.72</td><td>33.32</td></tr></table>

# 7.1 Implementation

We implemented our method in Python using the PyTorch framework and wrote custom CUDA kernels for rasterization that are extended versions of previous methods [Kopanas et al. 2021], and use the NVIDIA CUB sorting routines for the fast Radix sort [Merrill and Grimshaw 2010]. We also built an interactive viewer using the open-source SIBR [Bonopera et al. 2020], used for interactive viewing. We used this implementation to measure our achieved frame rates. The source code and all our data are available at: https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/

Optimization Details. For stability, we “warm-up” the computation in lower resolution. Specifically, we start the optimization using 4 times smaller image resolution and we upsample twice after 250 and 500 iterations.

SH coefficient optimization is sensitive to the lack of angular information. For typical “NeRF-like” captures where a central object

is observed by photos taken in the entire hemisphere around it, the optimization works well. However, if the capture has angular regions missing (e.g., when capturing the corner of a scene, or performing an “inside-out” [Hedman et al. 2016] capture) completely incorrect values for the zero-order component of the SH (i.e., the base or diffuse color) can be produced by the optimization. To overcome this problem we start by optimizing only the zero-order component, and then introduce one band of the SH after every 1000 iterations until all 4 bands of SH are represented.

# 7.2 Results and Evaluation

Results. We tested our algorithm on a total of 13 real scenes taken from previously published datasets and the synthetic Blender dataset [Mildenhall et al. 2020]. In particular, we tested our approach on the full set of scenes presented in Mip-Nerf360 [Barron et al. 2022], which is the current state of the art in NeRF rendering quality, two scenes from the Tanks&Temples dataset [2017] and two scenes provided by Hedman et al. [Hedman et al. 2018]. The scenes we chose have very different capture styles, and cover both bounded indoor scenes and large unbounded outdoor environments. We use the same hyperparameter configuration for all experiments in our evaluation. All results are reported running on an A6000 GPU, except for the Mip-NeRF360 method (see below).

In supplemental, we show a rendered video path for a selection of scenes that contain views far from the input photos.

Real-World Scenes. In terms of quality, the current state-of-theart is Mip-Nerf360 [Barron et al. 2021]. We compare against this method as a quality benchmark. We also compare against two of the most recent fast NeRF methods: InstantNGP [Müller et al. 2022] and Plenoxels [Fridovich-Keil and Yu et al. 2022].

We use a train/test split for datasets, using the methodology suggested by Mip-NeRF360, taking every 8th photo for test, for consistent and meaningful comparisons to generate the error metrics, using the standard PSNR, L-PIPS, and SSIM metrics used most frequently in the literature; please see Table 1. All numbers in the table are from our own runs of the author’s code for all previous methods, except for those of Mip-NeRF360 on their dataset, in which we copied the numbers from the original publication to avoid confusion about the current SOTA. For the images in our figures, we used our own run of Mip-NeRF360: the numbers for these runs are in Appendix D. We also show the average training time, rendering speed, and memory used to store optimized parameters. We report results for a basic configuration of InstantNGP (Base) that run for 35K iterations as well as a slightly larger network suggested by the authors (Big), and two configurations, 7K and 30K iterations for ours. We show

Table 3. PSNR Score for ablation runs. For this experiment, we manually downsampled high-resolution versions of each scene’s input images to the established rendering resolution of our other experiments. Doing so reduces random artifacts (e.g., due to JPEG compression in the pre-downscaled Mip-NeRF360 inputs).   

<table><tr><td></td><td>Truck-5K</td><td>Garden-5K</td><td>Bicycle-5K</td><td>Truck-30K</td><td>Garden-30K</td><td>Bicycle-30K</td><td>Average-5K</td><td>Average-30K</td></tr><tr><td>Limited-BW</td><td>14.66</td><td>22.07</td><td>20.77</td><td>13.84</td><td>22.88</td><td>20.87</td><td>19.16</td><td>19.19</td></tr><tr><td>Random Init</td><td>16.75</td><td>20.90</td><td>19.86</td><td>18.02</td><td>22.19</td><td>21.05</td><td>19.17</td><td>20.42</td></tr><tr><td>No-Split</td><td>18.31</td><td>23.98</td><td>22.21</td><td>20.59</td><td>26.11</td><td>25.02</td><td>21.50</td><td>23.90</td></tr><tr><td>No-SH</td><td>22.36</td><td>25.22</td><td>22.88</td><td>24.39</td><td>26.59</td><td>25.08</td><td>23.48</td><td>25.35</td></tr><tr><td>No-Clone</td><td>22.29</td><td>25.61</td><td>22.15</td><td>24.82</td><td>27.47</td><td>25.46</td><td>23.35</td><td>25.91</td></tr><tr><td>Isotropic</td><td>22.40</td><td>25.49</td><td>22.81</td><td>23.89</td><td>27.00</td><td>24.81</td><td>23.56</td><td>25.23</td></tr><tr><td>Full</td><td>22.71</td><td>25.82</td><td>23.18</td><td>24.81</td><td>27.70</td><td>25.65</td><td>23.90</td><td>26.05</td></tr></table>

the difference in visual quality for our two configurations in Fig. 6. In many cases, quality at 7K iterations is already quite good.

The training times vary over datasets and we report them separately. Note that image resolutions also vary over datasets. In the project website, we provide all the renders of test views we used to compute the statistics for all the methods (ours and previous work) on all scenes. Note that we kept the native input resolution for all renders.

The table shows that our fully converged model achieves quality that is on par and sometimes slightly better than the SOTA Mip-NeRF360 method; note that on the same hardware, their average training time was 48 hours2, compared to our 35-45min, and their rendering time is 10s/frame. We achieve comparable quality to InstantNGP and Plenoxels after 5-10m of training, but additional training time allows us to achieve SOTA quality which is not the case for the other fast methods. For Tanks & Temples, we achieve similar quality as the basic InstantNGP at a similar training time $\mathrm { \sim } 7 \mathrm { m i n }$ in our case).

We also show visual results of this comparison for a left-out test view for ours and the previous rendering methods selected for comparison in Fig. 5; the results of our method are for 30K iterations of training. We see that in some cases even Mip-NeRF360 has remaining artifacts that our method avoids (e.g., blurriness in vegetation – in Bicycle, Stump – or on the walls in Room). In the supplemental video and web page we provide comparisons of paths from a distance. Our method tends to preserve visual detail of wellcovered regions even from far away, which is not always the case for previous methods.

Synthetic Bounded Scenes. In addition to realistic scenes, we also evaluate our approach on the synthetic Blender dataset [Mildenhall et al. 2020]. The scenes in question provide an exhaustive set of views, are limited in size, and provide exact camera parameters. In such scenarios, we can achieve state-of-the-art results even with random initialization: we start training from 100K uniformly random Gaussians inside a volume that encloses the scene bounds. Our approach quickly and automatically prunes them to about 6–10K meaningful Gaussians. The final size of the trained model after 30K iterations reaches about 200–500K Gaussians per scene. We report and compare our achieved PSNR scores with previous methods in Table 2 using a white background for compatibility. Examples can

be seen in Fig. 10 (second image from the left) and in supplemental material. The trained synthetic scenes rendered at 180–300 FPS.

Compactness. In comparison to previous explicit scene representations, the anisotropic Gaussians used in our optimization are capable of modelling complex shapes with a lower number of parameters. We showcase this by evaluating our approach against the highly compact, point-based models obtained by [Zhang et al. 2022]. We start from their initial point cloud which is obtained by space carving with foreground masks and optimize until we break even with their reported PSNR scores. This usually happens within 2–4 minutes. We surpass their reported metrics using approximately one-fourth of their point count, resulting in an average model size of 3.8 MB, as opposed to their 9 MB. We note that for this experiment, we only used two degrees of our spherical harmonics, similar to theirs.

# 7.3 Ablations

We isolated the different contributions and algorithmic choices we made and constructed a set of experiments to measure their effect. Specifically we test the following aspects of our algorithm: initialization from SfM, our densification strategies, anisotropic covariance, the fact that we allow an unlimited number of splats to have gradients and use of spherical harmonics. The quantitative effect of each choice is summarized in Table 3.

Initialization from SfM. We also assess the importance of initializing the 3D Gaussians from the SfM point cloud. For this ablation, we uniformly sample a cube with a size equal to three times the extent of the input camera’s bounding box. We observe that our method performs relatively well, avoiding complete failure even without the SfM points. Instead, it degrades mainly in the background, see Fig. 7. Also in areas not well covered from training views, the random initialization method appears to have more floaters that cannot be removed by optimization. On the other hand, the synthetic NeRF dataset does not have this behavior because it has no background and is well constrained by the input cameras (see discussion above).

Densification. We next evaluate our two densification methods, more specifically the clone and split strategy described in Sec. 5. We disable each method separately and optimize using the rest of the method unchanged. Results show that splitting big Gaussians is important to allow good reconstruction of the background as seen in Fig. 8, while cloning the small Gaussians instead of splitting them allows for a better and faster convergence especially when thin structures appear in the scene.

![](images/40d000268ec40be791124502eca32390d937c5b1e2839aa61dbd84cb74b5a96f.jpg)

![](images/d2fa3d854708b5bea65db5df236825417d6d8328b68ee356501fa8dadc89f022.jpg)

![](images/8a44f49ef12fdfb9334b3b07d7077847a63e74e58c55f1ddf1a744d850f04d86.jpg)

![](images/1ef383bb84fc1a4d4c49e13303ceed84d208f754f2f9487db33349b0505b03f1.jpg)  
Fig. 7. Initialization with SfM points helps. Above: initialization with a random point cloud. Below: initialization using SfM points.

![](images/172981a96d5d630338fd2e6a45cdf066ddae6ba687eac501772314c84e670602.jpg)

![](images/15e3697c22bb6692c95738e888e51e9c036b10b613a4f3cfc8fac410555a6175.jpg)

![](images/d016470358058a454e14a134d2f487a8a8f2b5fa8117928841a808d086d1568a.jpg)

![](images/662499623719e86a419ceee1b3901a4883a9baa63b03d3ffcd0bb08c49f54082.jpg)

![](images/5b2b077fc025f33ea3a03935567fca3bb796b92c08cdd172f79c34b06edc7db9.jpg)

![](images/6e32cbf8e6c69fab87c34b46fb1ec770da14e03298202a1339abe088aa2239c1.jpg)  
Fig. 8. Ablation of densification strategy for the two cases "clone" and "split" (Sec. 5).

Unlimited depth complexity of splats with gradients. We evaluate if skipping the gradient computation after the $N$ front-most points

![](images/a8df98bd186e022a95c6b0f5ce0506cadf62cc00406f321571be29f66e47d265.jpg)

![](images/78270c79fdea236eb861b1f56dc6dd89f7d6c69c3a9bf156fed2bc121189a95a.jpg)  
Fig. 9. If we limit the number of points that receive gradients, the effect on visual quality is significant. Left: limit of 10 Gaussians that receive gradients. Right: our full method.

will give us speed without sacrificing quality, as suggested in Pulsar [Lassner and Zollhofer 2021]. In this test, we choose ${ \Nu } { = } 1 0$ , which is two times higher than the default value in Pulsar, but it led to unstable optimization because of the severe approximation in the gradient computation. For the Truck scene, quality degraded by 11dB in PSNR (see Table 3, Limited-BW), and the visual outcome is shown in Fig. 9 for Garden.

Anisotropic Covariance. An important algorithmic choice in our method is the optimization of the full covariance matrix for the 3D Gaussians. To demonstrate the effect of this choice, we perform an ablation where we remove anisotropy by optimizing a single scalar value that controls the radius of the 3D Gaussian on all three axes. The results of this optimization are presented visually in Fig. 10. We observe that the anisotropy significantly improves the quality of the 3D Gaussian’s ability to align with surfaces, which in turn allows for much higher rendering quality while maintaining the same number of points.

Spherical Harmonics. Finally, the use of spherical harmonics improves our overall PSNR scores since they compensate for the viewdependent effects (Table 3).

# 7.4 Limitations

Our method is not without limitations. In regions where the scene is not well observed we have artifacts; in such regions, other methods also struggle (e.g., Mip-NeRF360 in Fig. 11). Even though the anisotropic Gaussians have many advantages as described above, our method can create elongated artifacts or “splotchy” Gaussians (see Fig. 12); again previous methods also struggle in these cases.

We also occasionally have popping artifacts when our optimization creates large Gaussians; this tends to happen in regions with view-dependent appearance. One reason for these popping artifacts is the trivial rejection of Gaussians via a guard band in the rasterizer. A more principled culling approach would alleviate these artifacts. Another factor is our simple visibility algorithm, which can lead to Gaussians suddenly switching depth/blending order. This could be addressed by antialiasing, which we leave as future work. Also, we currently do not apply any regularization to our optimization; doing so would help with both the unseen region and popping artifacts.

While we used the same hyperparameters for our full evaluation, early experiments show that reducing the position learning rate can be necessary to converge in very large scenes (e.g., urban datasets).

![](images/f675edb203721d783b2b7771934f9b7626267ca6c632e57d32f715879a66a631.jpg)  
Fig. 10. We train scenes with Gaussian anisotropy disabled and enabled. The use of anisotropic volumetric splats enables modelling of fine structures and has a significant impact on visual quality. Note that for illustrative purposes, we restricted Ficus to use no more than 5k Gaussians in both configurations.

Even though we are very compact compared to previous pointbased approaches, our memory consumption is significantly higher than NeRF-based solutions. During training of large scenes, peak GPU memory consumption can exceed 20 GB in our unoptimized prototype. However, this figure could be significantly reduced by a careful low-level implementation of the optimization logic (similar to InstantNGP). Rendering the trained scene requires sufficient GPU memory to store the full model (several hundred megabytes for large-scale scenes) and an additional 30–500 MB for the rasterizer, depending on scene size and image resolution. We note that there are many opportunities to further reduce memory consumption of our method. Compression techniques for point clouds is a wellstudied field [De Queiroz and Chou 2016]; it would be interesting to see how such approaches could be adapted to our representation.

![](images/e45c524c57f57e6294e8a20cfd048e5ed2746772d0fedfba9cef956847304ead.jpg)  
Fig. 11. Comparison of failure artifacts: Mip-NeRF360 has “floaters” and grainy appearance (left, foreground), while our method produces coarse, anisoptropic Gaussians resulting in low-detail visuals (right, background). Train scene.

![](images/d306d771fbc97e44f24b8d83d4f6d9a31818683448daffc5c0da11162ea27113.jpg)  
Fig. 12. In views that have little overlap with those seen during training, our method may produce artifacts (right). Again, Mip-NeRF360 also has artifacts in these cases (left). DrJohnson scene.

# 8 DISCUSSION AND CONCLUSIONS

We have presented the first approach that truly allows real-time, high-quality radiance field rendering, in a wide variety of scenes and capture styles, while requiring training times competitive with the fastest previous methods.

Our choice of a 3D Gaussian primitive preserves properties of volumetric rendering for optimization while directly allowing fast splat-based rasterization. Our work demonstrates that – contrary to widely accepted opinion – a continuous representation is not strictly necessary to allow fast and high-quality radiance field training.

The majority $( \sim 8 0 \% )$ of our training time is spent in Python code, since we built our solution in PyTorch to allow our method to be easily used by others. Only the rasterization routine is implemented as optimized CUDA kernels. We expect that porting the remaining optimization entirely to CUDA, as e.g., done in InstantNGP [Müller et al. 2022], could enable significant further speedup for applications where performance is essential.

We also demonstrated the importance of building on real-time rendering principles, exploiting the power of the GPU and speed of software rasterization pipeline architecture. These design choices are the key to performance both for training and real-time rendering, providing a competitive edge in performance over previous volumetric ray-marching.

It would be interesting to see if our Gaussians can be used to perform mesh reconstructions of the captured scene. Aside from practical implications given the widespread use of meshes, this would allow us to better understand where our method stands exactly in the continuum between volumetric and surface representations.

In conclusion, we have presented the first real-time rendering solution for radiance fields, with rendering quality that matches the best expensive previous methods, with training times competitive with the fastest existing solutions.

# ACKNOWLEDGMENTS

This research was funded by the ERC Advanced grant FUNGRAPH No 788065 http://fungraph.inria.fr. The authors are grateful to Adobe for generous donations, the OPAL infrastructure from Université Côte d’Azur and for the HPC resources from GENCI–IDRIS (Grant 2022-AD011013409). The authors thank the anonymous reviewers for their valuable feedback, P. Hedman and A. Tewari for proofreading earlier drafts also T. Müller, A. Yu and S. Fridovich-Keil for helping with the comparisons.

# REFERENCES

Kara-Ali Aliev, Artem Sevastopolsky, Maria Kolos, Dmitry Ulyanov, and Victor Lempitsky. 2020. Neural Point-Based Graphics. In Computer Vision – ECCV 2020: 16th European Conference, Glasgow, UK, August 23–28, 2020, Proceedings, Part XXII. 696– 712.   
Jonathan T Barron, Ben Mildenhall, Matthew Tancik, Peter Hedman, Ricardo Martin-Brualla, and Pratul P Srinivasan. 2021. Mip-nerf: A multiscale representation for anti-aliasing neural radiance fields. In Proceedings of the IEEE/CVF International Conference on Computer Vision. 5855–5864.   
Jonathan T. Barron, Ben Mildenhall, Dor Verbin, Pratul P. Srinivasan, and Peter Hedman. 2022. Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields. CVPR (2022).   
Sebastien Bonopera, Jerome Esnault, Siddhant Prakash, Simon Rodriguez, Theo Thonat, Mehdi Benadel, Gaurav Chaurasia, Julien Philip, and George Drettakis. 2020. sibr: A System for Image Based Rendering. https://gitlab.inria.fr/sibr/sibr_core   
Mario Botsch, Alexander Hornung, Matthias Zwicker, and Leif Kobbelt. 2005. High-Quality Surface Splatting on Today’s GPUs. In Proceedings of the Second Eurographics / IEEE VGTC Conference on Point-Based Graphics (New York, USA) (SPBG’05). Eurographics Association, Goslar, DEU, 17–24.   
Chris Buehler, Michael Bosse, Leonard McMillan, Steven Gortler, and Michael Cohen. 2001. Unstructured lumigraph rendering. In Proc. SIGGRAPH.   
Gaurav Chaurasia, Sylvain Duchene, Olga Sorkine-Hornung, and George Drettakis. 2013. Depth synthesis and local warps for plausible image-based navigation. ACM Transactions on Graphics (TOG) 32, 3 (2013), 1–12.   
Anpei Chen, Zexiang Xu, Andreas Geiger, Jingyi Yu, and Hao Su. 2022b. TensoRF: Tensorial Radiance Fields. In European Conference on Computer Vision (ECCV).   
Zhiqin Chen, Thomas Funkhouser, Peter Hedman, and Andrea Tagliasacchi. 2022a. MobileNeRF: Exploiting the Polygon Rasterization Pipeline for Efficient Neural Field Rendering on Mobile Architectures. arXiv preprint arXiv:2208.00277 (2022).   
Ricardo L De Queiroz and Philip A Chou. 2016. Compression of 3D point clouds using a region-adaptive hierarchical transform. IEEE Transactions on Image Processing 25, 8 (2016), 3947–3956.   
Martin Eisemann, Bert De Decker, Marcus Magnor, Philippe Bekaert, Edilson De Aguiar, Naveed Ahmed, Christian Theobalt, and Anita Sellent. 2008. Floating textures. In Computer graphics forum, Vol. 27. Wiley Online Library, 409–418.   
John Flynn, Ivan Neulander, James Philbin, and Noah Snavely. 2016. Deepstereo: Learning to predict new views from the world’s imagery. In CVPR.   
Fridovich-Keil and Yu, Matthew Tancik, Qinhong Chen, Benjamin Recht, and Angjoo Kanazawa. 2022. Plenoxels: Radiance Fields without Neural Networks. In CVPR.   
Stephan J. Garbin, Marek Kowalski, Matthew Johnson, Jamie Shotton, and Julien Valentin. 2021. FastNeRF: High-Fidelity Neural Rendering at 200FPS. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). 14346–14355.   
Michael Goesele, Noah Snavely, Brian Curless, Hugues Hoppe, and Steven M Seitz. 2007. Multi-view stereo for community photo collections. In ICCV.   
Steven J Gortler, Radek Grzeszczuk, Richard Szeliski, and Michael F Cohen. 1996. The lumigraph. In Proceedings of the 23rd annual conference on Computer graphics and interactive techniques. 43–54.   
Markus Gross and Hanspeter (Eds) Pfister. 2011. Point-based graphics. Elsevier.   
Jeff P. Grossman and William J. Dally. 1998. Point Sample Rendering. In Rendering Techniques.   
Peter Hedman, Julien Philip, True Price, Jan-Michael Frahm, George Drettakis, and Gabriel Brostow. 2018. Deep blending for free-viewpoint image-based rendering. ACM Trans. on Graphics (TOG) 37, 6 (2018).   
Peter Hedman, Tobias Ritschel, George Drettakis, and Gabriel Brostow. 2016. Scalable Inside-Out Image-Based Rendering. ACM Transactions on Graphics (SIGGRAPH Asia Conference Proceedings) 35, 6 (December 2016). http://www-sop.inria.fr/reves/ Basilic/2016/HRDB16   
Peter Hedman, Pratul P. Srinivasan, Ben Mildenhall, Jonathan T. Barron, and Paul Debevec. 2021. Baking Neural Radiance Fields for Real-Time View Synthesis. ICCV (2021).   
Philipp Henzler, Niloy J Mitra, and Tobias Ritschel. 2019. Escaping plato’s cave: 3d shape from adversarial rendering. In Proceedings of the IEEE/CVF International Conference on Computer Vision. 9984–9993.   
Arno Knapitsch, Jaesik Park, Qian-Yi Zhou, and Vladlen Koltun. 2017. Tanks and temples: Benchmarking large-scale scene reconstruction. ACM Transactions on Graphics (ToG) 36, 4 (2017), 1–13.   
Georgios Kopanas, Thomas Leimkühler, Gilles Rainer, Clément Jambon, and George Drettakis. 2022. Neural Point Catacaustics for Novel-View Synthesis of Reflections. ACM Transactions on Graphics (SIGGRAPH Asia Conference Proceedings) 41, 6 (2022), 201. http://www-sop.inria.fr/reves/Basilic/2022/KLRJD22   
Georgios Kopanas, Julien Philip, Thomas Leimkühler, and George Drettakis. 2021. Point-Based Neural Rendering with Per-View Optimization. Computer Graphics Forum 40, 4 (2021), 29–43. https://doi.org/10.1111/cgf.14339   
Samuli Laine and Tero Karras. 2011. High-performance software rasterization on GPUs. In Proceedings of the ACM SIGGRAPH Symposium on High Performance Graphics. 79–88.

Christoph Lassner and Michael Zollhofer. 2021. Pulsar: Efficient Sphere-Based Neural Rendering. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 1440–1449.   
Marc Levoy and Pat Hanrahan. 1996. Light field rendering. In Proceedings of the 23rd annual conference on Computer graphics and interactive techniques. 31–42.   
Stephen Lombardi, Tomas Simon, Gabriel Schwartz, Michael Zollhoefer, Yaser Sheikh, and Jason Saragih. 2021. Mixture of volumetric primitives for efficient neural rendering. ACM Transactions on Graphics (TOG) 40, 4 (2021), 1–13.   
Duane G Merrill and Andrew S Grimshaw. 2010. Revisiting sorting for GPGPU stream architectures. In Proceedings of the 19th international conference on Parallel architectures and compilation techniques. 545–546.   
Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, and Ren Ng. 2020. NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis. In ECCV.   
Thomas Müller, Alex Evans, Christoph Schied, and Alexander Keller. 2022. Instant Neural Graphics Primitives with a Multiresolution Hash Encoding. ACM Trans. Graph. 41, 4, Article 102 (July 2022), 15 pages. https://doi.org/10.1145/3528223. 3530127   
Eric Penner and Li Zhang. 2017. Soft 3D reconstruction for view synthesis. ACM Transactions on Graphics (TOG) 36, 6 (2017), 1–11.   
Hanspeter Pfister, Matthias Zwicker, Jeroen van Baar, and Markus Gross. 2000. Surfels: Surface Elements as Rendering Primitives. In Proceedings of the 27th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH ’00). ACM Press/Addison-Wesley Publishing Co., USA, 335–342. https://doi.org/10.1145/ 344779.344936   
Christian Reiser, Songyou Peng, Yiyi Liao, and Andreas Geiger. 2021. KiloNeRF: Speeding up Neural Radiance Fields with Thousands of Tiny MLPs. In International Conference on Computer Vision (ICCV).   
Liu Ren, Hanspeter Pfister, and Matthias Zwicker. 2002. Object Space EWA Surface Splatting: A Hardware Accelerated Approach to High Quality Point Rendering. Computer Graphics Forum 21 (2002).   
Helge Rhodin, Nadia Robertini, Christian Richardt, Hans-Peter Seidel, and Christian Theobalt. 2015. A versatile scene model with differentiable visibility applied to generative pose estimation. In Proceedings of the IEEE International Conference on Computer Vision. 765–773.   
Gernot Riegler and Vladlen Koltun. 2020. Free view synthesis. In European Conference on Computer Vision. Springer, 623–640.   
Darius Rückert, Linus Franke, and Marc Stamminger. 2022. ADOP: Approximate Differentiable One-Pixel Point Rendering. ACM Trans. Graph. 41, 4, Article 99 (jul 2022), 14 pages. https://doi.org/10.1145/3528223.3530122   
Miguel Sainz and Renato Pajarola. 2004. Point-based rendering techniques. Computers and Graphics 28, 6 (2004), 869–879. https://doi.org/10.1016/j.cag.2004.08.014   
Johannes Lutz Schönberger and Jan-Michael Frahm. 2016. Structure-from-Motion Revisited. In Conference on Computer Vision and Pattern Recognition (CVPR).   
Markus Schütz, Bernhard Kerbl, and Michael Wimmer. 2022. Software Rasterization of 2 Billion Points in Real Time. Proc. ACM Comput. Graph. Interact. Tech. 5, 3, Article 24 (jul 2022), 17 pages. https://doi.org/10.1145/3543863   
Vincent Sitzmann, Justus Thies, Felix Heide, Matthias Nießner, Gordon Wetzstein, and Michael Zollhofer. 2019. Deepvoxels: Learning persistent 3d feature embeddings. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2437–2446.   
Noah Snavely, Steven M Seitz, and Richard Szeliski. 2006. Photo tourism: exploring photo collections in 3D. In Proc. SIGGRAPH.   
Carsten Stoll, Nils Hasler, Juergen Gall, Hans-Peter Seidel, and Christian Theobalt. 2011. Fast articulated motion tracking using a sums of gaussians body model. In 2011 International Conference on Computer Vision. IEEE, 951–958.   
Cheng Sun, Min Sun, and Hwann-Tzong Chen. 2022. Direct Voxel Grid Optimization: Super-fast Convergence for Radiance Fields Reconstruction. In CVPR.   
Towaki Takikawa, Alex Evans, Jonathan Tremblay, Thomas Müller, Morgan McGuire, Alec Jacobson, and Sanja Fidler. 2022. Variable bitrate neural fields. In ACM SIG-GRAPH 2022 Conference Proceedings. 1–9.   
Towaki Takikawa, Joey Litalien, Kangxue Yin, Karsten Kreis, Charles Loop, Derek Nowrouzezahrai, Alec Jacobson, Morgan McGuire, and Sanja Fidler. 2021. Neural Geometric Level of Detail: Real-time Rendering with Implicit 3D Shapes. (2021).   
Ayush Tewari, Justus Thies, Ben Mildenhall, Pratul Srinivasan, Edgar Tretschk, W Yifan, Christoph Lassner, Vincent Sitzmann, Ricardo Martin-Brualla, Stephen Lombardi, et al. 2022. Advances in neural rendering. In Computer Graphics Forum, Vol. 41. Wiley Online Library, 703–735.   
Justus Thies, Michael Zollhöfer, and Matthias Nießner. 2019. Deferred neural rendering: Image synthesis using neural textures. ACM Transactions on Graphics (TOG) 38, 4 (2019), 1–12.   
Angtian Wang, Peng Wang, Jian Sun, Adam Kortylewski, and Alan Yuille. 2023. VoGE: A Differentiable Volume Renderer using Gaussian Ellipsoids for Analysis-by-Synthesis. In The Eleventh International Conference on Learning Representations. https:// openreview.net/forum?id=AdPJb9cud_Y

Olivia Wiles, Georgia Gkioxari, Richard Szeliski, and Justin Johnson. 2020. Synsin: End-to-end view synthesis from a single image. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 7467–7477.   
Xiuchao Wu, Jiamin Xu, Zihan Zhu, Hujun Bao, Qixing Huang, James Tompkin, and Weiwei Xu. 2022. Scalable Neural Indoor Scene Rendering. ACM Transactions on Graphics (TOG) (2022).   
Yiheng Xie, Towaki Takikawa, Shunsuke Saito, Or Litany, Shiqin Yan, Numair Khan, Federico Tombari, James Tompkin, Vincent Sitzmann, and Srinath Sridhar. 2022. Neural fields in visual computing and beyond. In Computer Graphics Forum, Vol. 41. Wiley Online Library, 641–676.   
Qiangeng Xu, Zexiang Xu, Julien Philip, Sai Bi, Zhixin Shu, Kalyan Sunkavalli, and Ulrich Neumann. 2022. Point-nerf: Point-based neural radiance fields. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. 5438–5448.   
Wang Yifan, Felice Serena, Shihao Wu, Cengiz Öztireli, and Olga Sorkine-Hornung. 2019. Differentiable surface splatting for point-based geometry processing. ACM Transactions on Graphics (TOG) 38, 6 (2019), 1–14.   
Alex Yu, Ruilong Li, Matthew Tancik, Hao Li, Ren Ng, and Angjoo Kanazawa. 2021. PlenOctrees for Real-time Rendering of Neural Radiance Fields. In ICCV.   
Qiang Zhang, Seung-Hwan Baek, Szymon Rusinkiewicz, and Felix Heide. 2022. Differentiable Point-Based Radiance Fields for Efficient View Synthesis. In SIGGRAPH Asia 2022 Conference Papers (Daegu, Republic of Korea) (SA ’22). Association for Computing Machinery, New York, NY, USA, Article 7, 12 pages. https://doi.org/10. 1145/3550469.3555413   
Tinghui Zhou, Shubham Tulsiani, Weilun Sun, Jitendra Malik, and Alexei A Efros. 2016. View synthesis by appearance flow. In European conference on computer vision. Springer, 286–301.   
Matthias Zwicker, Hanspeter Pfister, Jeroen Van Baar, and Markus Gross. 2001a. EWA volume splatting. In Proceedings Visualization, 2001. VIS’01. IEEE, 29–538.   
Matthias Zwicker, Hanspeter Pfister, Jeroen van Baar, and Markus Gross. 2001b. Surface Splatting. In Proceedings of the 28th Annual Conference on Computer Graphics and Interactive Techniques (SIGGRAPH ’01). Association for Computing Machinery, New York, NY, USA, 371–378. https://doi.org/10.1145/383259.383300

# A DETAILS OF GRADIENT COMPUTATION

Recall that $\Sigma / \Sigma ^ { \prime }$ are the world/view space covariance matrices of the Gaussian, $q$ is the rotation, and ?? the scaling, ?? is the viewing transformation and $J$ the Jacobian of the affine approximation of the projective transformation. We can apply the chain rule to find the derivatives w.r.t. scaling and rotation:

$$
\frac {d \Sigma^ {\prime}}{d s} = \frac {d \Sigma^ {\prime}}{d \Sigma} \frac {d \Sigma}{d s} \tag {8}
$$

and

$$
\frac {d \Sigma^ {\prime}}{d q} = \frac {d \Sigma^ {\prime}}{d \Sigma} \frac {d \Sigma}{d q} \tag {9}
$$

Simplifying Eq. 5 using $U = J W$ and $\Sigma ^ { \prime }$ being the (symmetric) upper left $2 \times 2$ matrix of $U { \boldsymbol { \Sigma } } U ^ { T }$ , denoting matrix elements with subscripts, we can find the partial derivatives $\begin{array} { r } { \frac { \partial \Sigma ^ { \prime } } { \partial \Sigma _ { i j } } = \left( \begin{array} { l } { U _ { 1 , i } U _ { 1 , j } \ U _ { 1 , i } U _ { 2 , j } } \\ { U _ { 1 , j } U _ { 2 , i } \ U _ { 2 , i } U _ { 2 , j } } \end{array} \right) } \end{array}$ ??Σ?? ??

Next, we seek the derivatives $\textstyle { \frac { d \Sigma } { d s } }$ and $\textstyle { \frac { d \Sigma } { d q } }$ . Since $\Sigma = R S S ^ { T } R ^ { T }$ we can compute $M = R S$ and rewrite $\Sigma = M M ^ { T }$ . Thus, we can write $\begin{array} { r } { \frac { d \Sigma } { d s } = \mathbf { \bar { \Sigma } } _ { d M } ^ { d \Sigma } \frac { d M } { d s } } \end{array}$ and $\begin{array} { r } { { \frac { d \Sigma } { d q } } \ = \ { \frac { d \Sigma } { d M } } { \frac { d M } { d q } } } \end{array}$ ??Σ???? ???????? . Since the covariance matrix $\Sigma$ (and its gradient) is symmetric, the shared first part is compactly found by $\begin{array} { r } { \frac { d \Sigma } { d M } = 2 M ^ { T } } \end{array}$ . For scaling, we further have ??????, ?? $\begin{array} { r } { \frac { \partial M _ { i , j } } { \partial s _ { k } } = } \end{array}$ ?????? ????,?? if j = k . To derive gradients for rotation, we recall the 0 otherwise conversion from a unit quaternion $q$ with real part $q _ { r }$ and imaginary parts $q _ { i } , q _ { j } , q _ { k }$ to a rotation matrix $R$ :

$$
R (q) = 2 \left( \begin{array}{l l l} \frac {1}{2} - \left(q _ {j} ^ {2} + q _ {k} ^ {2}\right) & \left(q _ {i} q _ {j} - q _ {r} q _ {k}\right) & \left(q _ {i} q _ {k} + q _ {r} q _ {j}\right) \\ \left(q _ {i} q _ {j} + q _ {r} q _ {k}\right) & \frac {1}{2} - \left(q _ {i} ^ {2} + q _ {k} ^ {2}\right) & \left(q _ {j} q _ {k} - q _ {r} q _ {i}\right) \\ \left(q _ {i} q _ {k} - q _ {r} q _ {j}\right) & \left(q _ {j} q _ {k} + q _ {r} q _ {i}\right) & \frac {1}{2} - \left(q _ {i} ^ {2} + q _ {j} ^ {2}\right) \end{array} \right) \tag {10}
$$

As a result, we find the following gradients for the components of $q$

$$
\begin{array}{l} \frac {\partial M}{\partial q _ {r}} = 2 \left( \begin{array}{c c c} 0 & - s _ {y} q _ {k} & s _ {z} q _ {j} \\ s _ {x} q _ {k} & 0 & - s _ {z} q _ {i} \\ - s _ {x} q _ {j} & s _ {y} q _ {i} & 0 \end{array} \right), \qquad \frac {\partial M}{\partial q _ {i}} = 2 \left( \begin{array}{c c c} 0 & s _ {y} q _ {j} & s _ {z} q _ {k} \\ s _ {x} q _ {j} & - 2 s _ {y} q _ {i} & - s _ {z} q _ {r} \\ s _ {x} q _ {k} & s _ {y} q _ {r} & - 2 s _ {z} q _ {i} \end{array} \right) \\ \frac {\partial M}{\partial q _ {j}} = 2 \left( \begin{array}{c c c} - 2 s _ {x} q _ {j} & s _ {y} q _ {i} & s _ {z} q _ {r} \\ s _ {x} q _ {i} & 0 & s _ {z} q _ {k} \\ - s _ {x} q _ {r} & s _ {y} q _ {k} & - 2 s _ {z} q _ {j} \end{array} \right), \quad \frac {\partial M}{\partial q _ {k}} = 2 \left( \begin{array}{c c c} - 2 s _ {x} q _ {k} & - s _ {y} q _ {r} & s _ {z} q _ {i} \\ s _ {x} q _ {r} & - 2 s _ {y} q _ {k} & s _ {z} q _ {j} \\ s _ {x} q _ {i} & s _ {y} q _ {j} & 0 \end{array} \right) \tag {11} \\ \end{array}
$$

Deriving gradients for quaternion normalization is straightforward.

# B OPTIMIZATION AND DENSIFICATION ALGORITHM

Our optimization and densification algorithms are summarized in Algorithm 1.

Algorithm 1 Optimization and Densification ??, ℎ: width and height of the training images   
M←SfM Points Positions $S,C,A\gets$ InitAttributes( $\triangleright$ Covariances, Colors, Opacities $i\gets 0$ Iteration Count  
while not converged do $V,\hat{I}\gets$ SampleTrainingView( $\triangleright$ Camera V and Image $I\gets$ Rasterize(M,S,C,A,V) $\triangleright$ Alg.2 $L\gets$ Loss(I, $\hat{I}$ ) $\triangleright$ Loss $M,S,C,A\gets$ Adam( $\nabla L$ ) $\triangleright$ Backprop & Step  
if IsRefinementIteration(i) then  
for all Gaussians $(\mu ,\Sigma ,c,\alpha)$ in $(M,S,C,A)$ do  
if $\alpha < \epsilon$ or IsTooLarge $(\mu ,\Sigma)$ then $\triangleright$ Pruning  
RemoveGaussian()  
end if  
if $\nabla_{p}L > \tau_{p}$ then $\triangleright$ Densification  
if $\| S\| >\tau_S$ then $\triangleright$ Over-reconstruction  
SplitGaussian $(\mu ,\Sigma ,c,\alpha)$ else $\triangleright$ Under-reconstruction  
CloneGaussian $(\mu ,\Sigma ,c,\alpha)$ end if  
end if  
end for  
end if $i\gets i + 1$ end while

# C DETAILS OF THE RASTERIZER

Sorting. Our design is based on the assumption of a high load of small splats, and we optimize for this by sorting splats once for each frame using radix sort at the beginning. We split the screen into 16x16 pixel tiles (or bins). We create a list of splats per tile by instantiating each splat in each $1 6 \times 1 6$ tile it overlaps. This results in a moderate increase in Gaussians to process which however is amortized by simpler control flow and high parallelism of optimized GPU Radix sort [Merrill and Grimshaw 2010]. We assign a key for each splats instance with up to 64 bits where the lower 32 bits encode its projected depth and the higher bits encode the index of the overlapped tile. The exact size of the index depends on how many tiles fit the current resolution. Depth ordering is thus directly resolved for all splats in parallel with a single radix sort. After

sorting, we can efficiently produce per-tile lists of Gaussians to process by identifying the start and end of ranges in the sorted array with the same tile ID. This is done in parallel, launching one thread per 64-bit array element to compare its higher 32 bits with its two neighbors. Compared to [Lassner and Zollhofer 2021], our rasterization thus completely eliminates sequential primitive processing steps and produces more compact per-tile lists to traverse during the forward pass. We show a high-level overview of the rasterization approach in Algorithm 2.

Algorithm 2 GPU software rasterization of 3D Gaussians   
??, ??: Gaussian means and covariances in world space   
$w, h$ : width and height of the image to rasterize

?? : view configuration of current camera   
$C, A$ : Gaussian colors and opacities

function RASTERIZE(w, h, M, S, C, A, V)  
CullGaussian(p, V) $\triangleright$ Frustum Culling $M', S' \leftarrow$ ScreenspaceGaussians(M, S, V) $\triangleright$ Transform $T \leftarrow$ CreateTiles(w, h) $L, K \leftarrow$ DuplicateWithKeys(M', T) $\triangleright$ Indices and Keys  
SortByKey(K, L) $\triangleright$ Globally Sort $R \leftarrow$ IdentifyTileRanges(T, K) $I \leftarrow 0$ $\triangleright$ Init Canvas  
for all Tiles $t$ in $I$ do  
for all Pixels $i$ in $t$ do $r \leftarrow$ GetTileRange(R, t) $I[i] \leftarrow$ BlendInOrder(i, L, r, K, M', S', C, A)  
end for  
end for  
return $I$ end function

Numerical stability. During the backward pass, we reconstruct the intermediate opacity values needed for gradient computation by repeatedly dividing the accumulated opacity from the forward pass by each Gaussian’s $\alpha$ . Implemented naïvely, this process is prone to numerical instabilities (e.g., division by 0). To address this, both in the forward and backward pass, we skip any blending updates with $\alpha < \epsilon$ (we choose $\epsilon$ as ${ \frac { 1 } { 2 5 5 } } { \mathrm { ; } }$ ) and also clamp $\alpha$ with 0.99 from above. Finally, before a Gaussian is included in the forward rasterization pass, we compute the accumulated opacity if we were to include it and stop front-to-back blending before it can exceed 0.9999.

# D PER-SCENE ERROR METRICS

Tables 4–9 list the various collected error metrics for our evaluation over all considered techniques and real-world scenes. We list both the copied Mip-NeRF360 numbers and those of our runs used to generate the images in the paper; averages for these over the full Mip-NeRF360 dataset are PSNR 27.58, SSIM 0.790, and LPIPS 0.240.

Table 4. SSIM scores for Mip-NeRF360 scenes. $^ \dagger$ copied from original paper.   

<table><tr><td></td><td>bicycle</td><td>flowers</td><td>garden</td><td>stump</td><td>treehill</td><td>room</td><td>counter</td><td>kitchen</td><td>bonsai</td></tr><tr><td>Plenoxels</td><td>0.496</td><td>0.431</td><td>0.6063</td><td>0.523</td><td>0.509</td><td>0.8417</td><td>0.759</td><td>0.648</td><td>0.814</td></tr><tr><td>INGP-Base</td><td>0.491</td><td>0.450</td><td>0.649</td><td>0.574</td><td>0.518</td><td>0.855</td><td>0.798</td><td>0.818</td><td>0.890</td></tr><tr><td>INGP-Big</td><td>0.512</td><td>0.486</td><td>0.701</td><td>0.594</td><td>0.542</td><td>0.871</td><td>0.817</td><td>0.858</td><td>0.906</td></tr><tr><td>Mip-NeRF360†</td><td>0.685</td><td>0.583</td><td>0.813</td><td>0.744</td><td>0.632</td><td>0.913</td><td>0.894</td><td>0.920</td><td>0.941</td></tr><tr><td>Mip-NeRF360</td><td>0.685</td><td>0.584</td><td>0.809</td><td>0.745</td><td>0.631</td><td>0.910</td><td>0.892</td><td>0.917</td><td>0.938</td></tr><tr><td>Ours-7k</td><td>0.675</td><td>0.525</td><td>0.836</td><td>0.728</td><td>0.598</td><td>0.884</td><td>0.873</td><td>0.900</td><td>0.910</td></tr><tr><td>Ours-30k</td><td>0.771</td><td>0.605</td><td>0.868</td><td>0.775</td><td>0.638</td><td>0.914</td><td>0.905</td><td>0.922</td><td>0.938</td></tr></table>

Table 5. PSNR scores for Mip-NeRF360 scenes. † copied from original paper.   

<table><tr><td></td><td>bicycle</td><td>flowers</td><td>garden</td><td>stump</td><td>treehill</td><td>room</td><td>counter</td><td>kitchen</td><td>bonsai</td></tr><tr><td>Plenoxels</td><td>21.912</td><td>20.097</td><td>23.4947</td><td>20.661</td><td>22.248</td><td>27.594</td><td>23.624</td><td>23.420</td><td>24.669</td></tr><tr><td>INGP-Base</td><td>22.193</td><td>20.348</td><td>24.599</td><td>23.626</td><td>22.364</td><td>29.269</td><td>26.439</td><td>28.548</td><td>30.337</td></tr><tr><td>INGP-Big</td><td>22.171</td><td>20.652</td><td>25.069</td><td>23.466</td><td>22.373</td><td>29.690</td><td>26.691</td><td>29.479</td><td>30.685</td></tr><tr><td>Mip-NeRF360†</td><td>24.37</td><td>21.73</td><td>26.98</td><td>26.40</td><td>22.87</td><td>31.63</td><td>29.55</td><td>32.23</td><td>33.46</td></tr><tr><td>Mip-NeRF360</td><td>24.305</td><td>21.649</td><td>26.875</td><td>26.175</td><td>22.929</td><td>31.467</td><td>29.447</td><td>31.989</td><td>33.397</td></tr><tr><td>Ours-7k</td><td>23.604</td><td>20.515</td><td>26.245</td><td>25.709</td><td>22.085</td><td>28.139</td><td>26.705</td><td>28.546</td><td>28.850</td></tr><tr><td>Ours-30k</td><td>25.246</td><td>21.520</td><td>27.410</td><td>26.550</td><td>22.490</td><td>30.632</td><td>28.700</td><td>30.317</td><td>31.980</td></tr></table>

Table 6. LPIPS scores for Mip-NeRF360 scenes. † copied from original paper.   

<table><tr><td></td><td>bicycle</td><td>flowers</td><td>garden</td><td>stump</td><td>treehill</td><td>room</td><td>counter</td><td>kitchen</td><td>bonsai</td></tr><tr><td>Plenoxels</td><td>0.506</td><td>0.521</td><td>0.3864</td><td>0.503</td><td>0.540</td><td>0.4186</td><td>0.441</td><td>0.447</td><td>0.398</td></tr><tr><td>INGP-Base</td><td>0.487</td><td>0.481</td><td>0.312</td><td>0.450</td><td>0.489</td><td>0.301</td><td>0.342</td><td>0.254</td><td>0.227</td></tr><tr><td>INGP-Big</td><td>0.446</td><td>0.441</td><td>0.257</td><td>0.421</td><td>0.450</td><td>0.261</td><td>0.306</td><td>0.195</td><td>0.205</td></tr><tr><td>Mip-NeRF360†</td><td>0.301</td><td>0.344</td><td>0.170</td><td>0.261</td><td>0.339</td><td>0.211</td><td>0.204</td><td>0.127</td><td>0.176</td></tr><tr><td>Mip-NeRF360</td><td>0.305</td><td>0.346</td><td>0.171</td><td>0.265</td><td>0.347</td><td>0.213</td><td>0.207</td><td>0.128</td><td>0.179</td></tr><tr><td>Ours-7k</td><td>0.318</td><td>0.417</td><td>0.153</td><td>0.287</td><td>0.404</td><td>0.272</td><td>0.254</td><td>0.161</td><td>0.244</td></tr><tr><td>Ours-30k</td><td>0.205</td><td>0.336</td><td>0.103</td><td>0.210</td><td>0.317</td><td>0.220</td><td>0.204</td><td>0.129</td><td>0.205</td></tr></table>

Table 7. SSIM scores for Tanks&Temples and Deep Blending scenes.   

<table><tr><td></td><td>Truck</td><td>Train</td><td>Dr Johnson</td><td>Playroom</td></tr><tr><td>Plenoxels</td><td>0.774</td><td>0.663</td><td>0.787</td><td>0.802</td></tr><tr><td>INGP-Base</td><td>0.779</td><td>0.666</td><td>0.839</td><td>0.754</td></tr><tr><td>INGP-Big</td><td>0.800</td><td>0.689</td><td>0.854</td><td>0.779</td></tr><tr><td>Mip-NeRF360</td><td>0.857</td><td>0.660</td><td>0.901</td><td>0.900</td></tr><tr><td>Ours-7k</td><td>0.840</td><td>0.694</td><td>0.853</td><td>0.896</td></tr><tr><td>Ours-30k</td><td>0.879</td><td>0.802</td><td>0.899</td><td>0.906</td></tr></table>

Table 8. PSNR scores for Tanks&Temples and Deep Blending scenes.   

<table><tr><td></td><td>Truck</td><td>Train</td><td>Dr Johnson</td><td>Playroom</td></tr><tr><td>Plenoxels</td><td>23.221</td><td>18.927</td><td>23.142</td><td>22.980</td></tr><tr><td>INGP-Base</td><td>23.260</td><td>20.170</td><td>27.750</td><td>19.483</td></tr><tr><td>INGP-Big</td><td>23.383</td><td>20.456</td><td>28.257</td><td>21.665</td></tr><tr><td>Mip-NeRF360</td><td>24.912</td><td>19.523</td><td>29.140</td><td>29.657</td></tr><tr><td>Ours-7k</td><td>23.506</td><td>18.892</td><td>26.306</td><td>29.245</td></tr><tr><td>Ours-30k</td><td>25.187</td><td>21.097</td><td>28.766</td><td>30.044</td></tr></table>

Table 9. LPIPS scores for Tanks&Temples and Deep Blending scenes.   

<table><tr><td></td><td>Truck</td><td>Train</td><td>Dr Johnson</td><td>Playroom</td></tr><tr><td>Plenoxels</td><td>0.335</td><td>0.422</td><td>0.521</td><td>0.499</td></tr><tr><td>INGP-Base</td><td>0.274</td><td>0.386</td><td>0.381</td><td>0.465</td></tr><tr><td>INGP-Big</td><td>0.249</td><td>0.360</td><td>0.352</td><td>0.428</td></tr><tr><td>Mip-NeRF360</td><td>0.159</td><td>0.354</td><td>0.237</td><td>0.252</td></tr><tr><td>Ours-7k</td><td>0.209</td><td>0.350</td><td>0.343</td><td>0.291</td></tr><tr><td>Ours-30k</td><td>0.148</td><td>0.218</td><td>0.244</td><td>0.241</td></tr></table>