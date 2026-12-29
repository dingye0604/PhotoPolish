# Mathematical & Algorithmic Reference (`sensor-dust-removal`)

This skill implements a 100% deterministic, non-AI computational photography pipeline combining classical optics, robust multi-frame statistics, mathematical morphology, wavelet frequency separation, and partial differential equations (PDEs).

## 1. Physical Dust Formation Model (Zhou & Lin, CVPR 2007)

Dust particles resting on a camera's sensor cover glass / IR-cut filter at distance $d$ from the CMOS plane intercept a fraction of the converging light cone from the lens exit pupil. In **linear radiance** (after subtracting the sensor black level $B$), this creates a multiplicative attenuation shadow:

$$I_{\text{obs}}(x, y) - B = T_{F, \text{fl}}(x, y) \cdot \bigl(I_{\text{true}}(x, y) - B\bigr), \qquad T = 1 - O * P_F \in (0, 1]$$

where $O(u, v) \ge 0$ is the physical particle opacity on the cover glass and $P_F$ is the aperture blur kernel (disk PSF of radius $R_F \propto d / F$).

## 2. Zoom Exit-Pupil Radial Parallax Alignment

On zoom lenses, changing focal length $\text{fl}$ shifts the exit pupil distance $z_{\text{ep}}(\text{fl})$, changing the chief ray angle at frame edges and displacing dust shadows radially around the optical center $(y_0, x_0)$:

$$\mathbf{r}_{\text{shadow}}(\text{fl}) = s(\text{fl}) \cdot \mathbf{r}_{\text{ref}}$$

`calibrate` measures $s(\text{fl})$ across focal-length bins using outer anchor dust spots, warps all reference-aperture RAWs into a canonical dust plane, and computes pixel-wise robust Z-scores across $N$ frames:

$$z(u, v) = \frac{\text{median}_i(h_i)}{\bigl(1.4826 \cdot \text{MAD}_i(h_i)\bigr) / \sqrt{N}}$$

where $h_i = \log I_i - \text{blur}(\log I_i)$. Hysteresis thresholding + morphological closing isolates all true dust spots and lint fibers while rejecting scene textures (mountains, birds, buildings). A second pass computes **halo-free** background via normalized convolution excluding the dilated dust mask.

## 3. Aperture PSF Optical Adaptation

Because total integrated optical depth $\iint (1 - T_F)\,dx\,dy$ is physically conserved across apertures:
- **Narrower apertures** (e.g., `f/22` from `f/16` prior): Richardson-Lucy deconvolution of absorption $A_{16} = 1 - T_{16}$ sharpens and deepens the dust shadow accurately.
- **Wider apertures** (e.g., `f/10`, `f/5` from `f/16` prior): Gaussian convolution of $A_{16}$ widens and softens the shadow while conserving total optical depth.

## 4. Camera-Generated JPG Alignment & Tone-Curve Inversion

In-camera JPGs differ from RAW in two critical ways:
1. **In-camera Lens Distortion Correction**: Radial warp $r_{\text{raw}} = r_{\text{jpg}} \cdot \bigl(k_1(\text{fl}) + k_2(\text{fl}) \, r_{\text{norm}}^2\bigr)$, calibrated directly by maximizing edge correlation between matched RAW and JPG pairs across focal lengths.
2. **Picture Control Nonlinear Tone Curve**: In-camera S-curves amplify dust contrast non-uniformly by $1.5\times\text{–}3.5\times$ across shadows/midtones/highlights. Quantile matching between each paired linear RAW and JPG recovers the exact monotonic per-channel curve $y = f_c(x)$, allowing exact flat-field correction via:

$$y_{\text{clean}} = f_c\!\left(\frac{f_c^{-1}(y_{\text{obs}})}{T(x, y)}\right)$$

## 5. Smooth-Sky Faint-Dust Detection & Subject/Bird Shield

For faint `1%–3%` sky specks that fall in sensor regions occluded by ground/mountains in other frames:
- **Subject & Bird Shield**: High-gradient edges (`grad_mag > 0.032` on smoothed luminance, `grad_raw > 0.065` unsmoothed) and compact dark silhouettes (`lum < 0.78 * local_sky_bg`) outside the multi-frame dust prior are dilated into an impenetrable protection mask (`bird_shield` and `ridge_wall`).
- **Morphological Black Top-Hat**: Inside `smooth_sky_zone` (low local texture energy, outside `ridge_wall` and clipped highlights), separable morphological closing minus residual:

$$\text{BTH}(r) = \text{close}_r(\text{resid}) - \text{resid}$$

isolates compact dust specks and thin fibers while completely ignoring broad clouds and illumination gradients. Connected components are hole-filled (`binary_fill_holes`) to prevent unmasked interior dust pixels from poisoning PDE boundary conditions.

## 6. Wavelet Frequency Separation + Biharmonic / Neumann PDE

Inspired by **darktable**'s `retouch` module (`src/iop/retouch.cc`) and 4th-order variational inpainting:
1. **Frequency Separation** in linear radiance (4 Bayer sub-planes `[R, G1, G2, B]` for RAW; tone-curve-linearized `[R, G, B]` for JPG):
   $$I = I_{\text{low}} + I_{\text{high}}, \qquad I_{\text{low}} = G_{\sigma}(I)$$
   Here $I_{\text{high}}$ holds 100% of the authentic camera ISO grain and micro-texture, while $I_{\text{low}}$ holds the smooth sky gradient and all optically soft dust shadows.
2. **Exact Sparse PDE Repair on $I_{\text{low}}$**:
   - **Open sky / clouds** (hole does not touch `invalid_pde_boundary`): solves the exact 13-point **4th-order Biharmonic equation** $\nabla^4 u = 0$, matching both boundary intensity *and* boundary slope (eliminating gradient kinks on smooth skies).
   - **Dust touching a sharp subject edge** (e.g., curved fiber touching a snow mountain ridge): solves the 5-point **Laplace equation** $\nabla^2 u = 0$ with **homogeneous Neumann boundary condition** ($\partial u / \partial n = 0$) along `invalid_pde_boundary`, reading Dirichlet values *exclusively* from clean sky pixels—eliminating both white-snow bleed and dark-blue Gibbs ringing while keeping the ridge razor-sharp.
3. **Recombination**: $I_{\text{final}} = I_{\text{low, repaired}} + I_{\text{high, original}}$, preserving 100% authentic original sensor grain.
4. **Textured Subjects**: Dust spots landing directly on textured subjects (snow rocks, temple carvings, grass) bypass PDE fill and use physical flat-field division $I / T$ to recover underlying detail.
