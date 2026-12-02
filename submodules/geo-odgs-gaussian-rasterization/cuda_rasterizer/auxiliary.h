/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#ifndef CUDA_RASTERIZER_AUXILIARY_H_INCLUDED
#define CUDA_RASTERIZER_AUXILIARY_H_INCLUDED

#include "config.h"
#include "stdio.h"
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)
#define NUM_WARPS (BLOCK_SIZE/32)

__forceinline__ __device__ float clampf(float v, float lo, float hi)
{
	return fminf(hi, fmaxf(lo, v));
}

__forceinline__ __device__ bool isFinite(float v)
{
	return isfinite(v);
}

__forceinline__ __device__ bool isFinite(const float2 v)
{
	return isFinite(v.x) && isFinite(v.y);
}

__forceinline__ __device__ bool isFinite(const float3 v)
{
	return isFinite(v.x) && isFinite(v.y) && isFinite(v.z);
}

__forceinline__ __device__ float dot3(const float3 a, const float3 b)
{
	return a.x * b.x + a.y * b.y + a.z * b.z;
}

__forceinline__ __device__ float3 add3(const float3 a, const float3 b)
{
	return { a.x + b.x, a.y + b.y, a.z + b.z };
}

__forceinline__ __device__ float3 sub3(const float3 a, const float3 b)
{
	return { a.x - b.x, a.y - b.y, a.z - b.z };
}

__forceinline__ __device__ float3 mul3(const float3 a, const float s)
{
	return { a.x * s, a.y * s, a.z * s };
}

__forceinline__ __device__ float3 cross3(const float3 a, const float3 b)
{
	return {
		a.y * b.z - a.z * b.y,
		a.z * b.x - a.x * b.z,
		a.x * b.y - a.y * b.x
	};
}

// Per-Gaussian frame shared by the forward and backward render kernels.
struct OmniTangentFrame
{
	float4 u0_st;  // xyz: u0 (unit mean ray, camera space), w: tau
	float4 ex_ct;  // xyz: ex = (W/2pi) * e_phi,             w: cos(theta0)
	float4 ey_d;   // xyz: ey = -(H/pi) * e_theta,           w: depth |t|
};

// Shared tangent geometry (Eq. (2)).
struct OmniTangentGeom
{
	float r;          // |t| (epsilon-guarded)
	float r_xz;       // sqrt(tx^2 + tz^2) (epsilon-guarded)
	float sin_theta0; // -ty / r
	float cos_theta0; // r_xz_raw / r  (>= 0)
	float3 u0;        // t / r
	float3 e_phi;     // unit azimuth tangent:   (cos(phi0), 0, -sin(phi0))
	float3 e_theta;   // unit elevation tangent: e_phi x u0
};

__forceinline__ __device__ OmniTangentGeom makeOmniTangentGeom(const float3 t)
{
	const float e = 0.0000001f;
	OmniTangentGeom g;
	const float r_xz_raw = sqrtf(t.x * t.x + t.z * t.z);
	g.r = sqrtf(t.x * t.x + t.y * t.y + t.z * t.z) + e;
	g.r_xz = r_xz_raw + e;
	const float inv_r = 1.0f / g.r;
	g.u0 = { t.x * inv_r, t.y * inv_r, t.z * inv_r };
	g.sin_theta0 = -t.y * inv_r;
	g.cos_theta0 = r_xz_raw * inv_r;
	if (r_xz_raw > 1.0e-6f)
	{
		const float inv_r_xz = 1.0f / r_xz_raw;
		g.e_phi = { t.z * inv_r_xz, 0.0f, -t.x * inv_r_xz };
	}
	else
	{
		// Use a fixed azimuth tangent near the poles (Sec. 3.4).
		g.e_phi = { 1.0f, 0.0f, 0.0f };
	}
	g.e_theta = cross3(g.e_phi, g.u0);
	return g;
}

// Mahalanobis support threshold at alpha = 1/255 (Eq. (12)).
__forceinline__ __device__ float omniSupportTau(const float opacity)
{
	return 2.0f * logf(255.0f * opacity);
}

// ERP-scaled tangent basis (Eq. (4)).
__forceinline__ __device__ OmniTangentFrame makeOmniTangentFrame(
	const OmniTangentGeom& g,
	const int W,
	const int H,
	const float depth,
	const float tau)
{
	const float pi = 3.14159265358979323846f;
	const float two_pi = 6.28318530717958647692f;
	const float kx = (float)W / two_pi;
	const float ky = (float)H / pi;
	OmniTangentFrame f;
	f.u0_st = { g.u0.x, g.u0.y, g.u0.z, tau };
	f.ex_ct = { kx * g.e_phi.x, kx * g.e_phi.y, kx * g.e_phi.z, g.cos_theta0 };
	f.ey_d = { -ky * g.e_theta.x, -ky * g.e_theta.y, -ky * g.e_theta.z, depth };
	return f;
}

// ERP pixel to unit ray (Eq. (1)).
__forceinline__ __device__ float3 pixelRayDirection(const float2 pix, const int W, const int H)
{
	const float pi = 3.14159265358979323846f;
	const float two_pi = 6.28318530717958647692f;
	const float lambda = (pix.x / (float)W - 0.5f) * two_pi;
	const float theta = (0.5f - pix.y / (float)H) * pi;
	float sin_lambda, cos_lambda, sin_theta, cos_theta;
	sincosf(lambda, &sin_lambda, &cos_lambda);
	sincosf(theta, &sin_theta, &cos_theta);
	return { cos_theta * sin_lambda, -sin_theta, cos_theta * cos_lambda };
}

// Exclude near-antipodal rays and clamp near-coincident rays (Sec. 3.4).
#define OMNI_Q_CUTOFF (-0.999f)
#define OMNI_Q_MAX (0.9999999f)

// Orthographic lower bound with a rounding margin (Eqs. (12) and (15)).
__forceinline__ __device__ bool omniOrthoReject(const float4 conic_opacity, const float dx_o, const float dy_o, const float tau)
{
	const float Qo = conic_opacity.x * dx_o * dx_o + conic_opacity.z * dy_o * dy_o + 2.0f * conic_opacity.y * dx_o * dy_o;
	return Qo > tau * 1.00001f + 1.0e-5f;
}

// Squared log-map scale (Eq. (5)). Factoring 1 - q^2 helps near q = 1.
__forceinline__ __device__ float omniLogMapAlpha2(const float q)
{
	const float g = acosf(q);
	const float s2 = (1.0f - q) * (1.0f + q);
	return g * g / s2;
}

// Log-map scale and derivative (Eqs. (11) and (32)).
__forceinline__ __device__ void omniLogMapAlphaPair(const float q, float& alpha, float& dalpha_dq)
{
	const float g = acosf(q);
	const float s2 = (1.0f - q) * (1.0f + q);
	const float inv_s = rsqrtf(s2);
	alpha = g * inv_s;
	if (g < 0.03f)
	{
		dalpha_dq = -(1.0f / 3.0f) - (2.0f / 15.0f) * g * g;
	}
	else
	{
		const float sin_g = s2 * inv_s;
		dalpha_dq = (g * q - sin_g) * inv_s * inv_s * inv_s;
	}
}

// Spherical harmonics coefficients
__device__ const float SH_C0 = 0.28209479177387814f;
__device__ const float SH_C1 = 0.4886025119029199f;
__device__ const float SH_C2[] = {
	1.0925484305920792f,
	-1.0925484305920792f,
	0.31539156525252005f,
	-1.0925484305920792f,
	0.5462742152960396f
};
__device__ const float SH_C3[] = {
	-0.5900435899266435f,
	2.890611442640554f,
	-0.4570457994644658f,
	0.3731763325901154f,
	-0.4570457994644658f,
	1.445305721320277f,
	-0.5900435899266435f
};

__forceinline__ __device__ float ndc2Pix(float v, int S)
{
	return ((v + 1.0) * S - 1.0) * 0.5;
}

// Half-open tile rectangles split at the ERP seam, with optional row bounds.
struct OmniTileBounds
{
	uint2 rect_min0;
	uint2 rect_max0;
	uint2 rect_min1;
	uint2 rect_max1;
	int rect_count;
	int rows_valid;
	uint2 rows;            // tile rows [rows.x, rows.y)
	float center_x;        // pixel column of the mean
	float s0, c0;          // sin / cos of the mean elevation theta0
	float See, Sen, Snn;   // rho^2 * Sigma in (east, north) radians^2
	float cosG, sincG, N;  // cos / sinc of the max geodesic radius G, north extent
};

__forceinline__ __device__ void clearOmniTileBounds(OmniTileBounds& bounds)
{
	bounds.rect_min0 = { 0, 0 };
	bounds.rect_max0 = { 0, 0 };
	bounds.rect_min1 = { 0, 0 };
	bounds.rect_max1 = { 0, 0 };
	bounds.rect_count = 0;
	bounds.rows_valid = 0;
}

__forceinline__ __device__ void getRectFromPixelBounds(
	const float x_min,
	const float x_max,
	const float y_min,
	const float y_max,
	uint2& rect_min,
	uint2& rect_max,
	dim3 grid)
{
	rect_min = { 0, 0 };
	rect_max = { 0, 0 };
	if (!isFinite(x_min) || !isFinite(x_max) || !isFinite(y_min) || !isFinite(y_max) ||
		x_max < x_min || y_max < y_min)
		return;

	const int min_px_x = max(0, (int)floorf(x_min));
	const int min_px_y = max(0, (int)floorf(y_min));
	const int max_px_x = max(0, (int)ceilf(x_max));
	const int max_px_y = max(0, (int)ceilf(y_max));

	rect_min = {
		min(grid.x, (uint32_t)(min_px_x / BLOCK_X)),
		min(grid.y, (uint32_t)(min_px_y / BLOCK_Y))
	};
	rect_max = {
		min(grid.x, (uint32_t)(max_px_x / BLOCK_X + 1)),
		min(grid.y, (uint32_t)(max_px_y / BLOCK_Y + 1))
	};
}

// Spherical-cap tile bounds with seam wrapping (Sec. 3.3).
__forceinline__ __device__ OmniTileBounds getOmniCapTileBounds(
	const float center_px_x,
	const float theta0,
	const float cos_theta0,
	const float gamma_max,
	const int W,
	const int H,
	dim3 grid)
{
	OmniTileBounds bounds;
	clearOmniTileBounds(bounds);
	if (W <= 0 || H <= 0 || !isFinite(center_px_x) || !isFinite(theta0) ||
		!isFinite(gamma_max) || gamma_max <= 0.0f)
		return bounds;

	const float pi = 3.14159265358979323846f;
	const float two_pi = 6.28318530717958647692f;
	const float Wf = (float)W;
	const float Hf = (float)H;

	float center_x = fmodf(center_px_x, Wf);
	if (center_x < 0.0f)
		center_x += Wf;

	const float theta_min = clampf(theta0 - gamma_max, -0.5f * pi, 0.5f * pi);
	const float theta_max = clampf(theta0 + gamma_max, -0.5f * pi, 0.5f * pi);
	const float y_min = (0.5f - theta_max / pi) * Hf;
	const float y_max = (0.5f - theta_min / pi) * Hf;

	const bool reaches_pole = fabsf(theta0) + gamma_max >= 0.5f * pi;
	float lon_delta = pi;
	if (!reaches_pole)
	{
		const float denom = fmaxf(fabsf(cos_theta0), 1.0e-6f);
		lon_delta = asinf(clampf(sinf(gamma_max) / denom, -1.0f, 1.0f));
	}

	const float x_delta = lon_delta * Wf / two_pi;
	if (!isFinite(lon_delta) || reaches_pole || x_delta >= 0.5f * Wf)
	{
		getRectFromPixelBounds(0.0f, Wf - 1.0f, y_min, y_max, bounds.rect_min0, bounds.rect_max0, grid);
		bounds.rect_count = ((bounds.rect_max0.x - bounds.rect_min0.x) * (bounds.rect_max0.y - bounds.rect_min0.y)) > 0 ? 1 : 0;
		return bounds;
	}

	const float x_min = center_x - x_delta;
	const float x_max = center_x + x_delta;
	if (x_min < 0.0f)
	{
		getRectFromPixelBounds(x_min + Wf, Wf - 1.0f, y_min, y_max, bounds.rect_min0, bounds.rect_max0, grid);
		getRectFromPixelBounds(0.0f, x_max, y_min, y_max, bounds.rect_min1, bounds.rect_max1, grid);
		bounds.rect_count = 2;
	}
	else if (x_max >= Wf)
	{
		getRectFromPixelBounds(x_min, Wf - 1.0f, y_min, y_max, bounds.rect_min0, bounds.rect_max0, grid);
		getRectFromPixelBounds(0.0f, x_max - Wf, y_min, y_max, bounds.rect_min1, bounds.rect_max1, grid);
		bounds.rect_count = 2;
	}
	else
	{
		getRectFromPixelBounds(x_min, x_max, y_min, y_max, bounds.rect_min0, bounds.rect_max0, grid);
		bounds.rect_count = ((bounds.rect_max0.x - bounds.rect_min0.x) * (bounds.rect_max0.y - bounds.rect_min0.y)) > 0 ? 1 : 0;
	}

	return bounds;
}

// Opacity-aware support ellipse bounds (Eqs. (17)-(20)).
__forceinline__ __device__ OmniTileBounds getOmniEllipseTileBounds(
	const float center_px_x,
	const float theta0,
	const float cos_theta0,
	const float3 cov,
	const float rho,
	const float cap_gamma,
	const int W,
	const int H,
	dim3 grid)
{
	const float pi = 3.14159265358979323846f;
	const float two_pi = 6.28318530717958647692f;
	const float kx = (float)W / two_pi, ky = (float)H / pi;
	// Angular half-extents and maximum radius (Eq. (18)).
	const float E = rho * sqrtf(cov.x) / kx;
	const float N = rho * sqrtf(cov.z) / ky;
	const float sxx = cov.x / (kx * kx), sxy = cov.y / (kx * ky), syy = cov.z / (ky * ky);
	const float mid = 0.5f * (sxx + syy);
	const float G = rho * sqrtf(mid + sqrtf(fmaxf(0.f, mid * mid - (sxx * syy - sxy * sxy))));
	if (!(G < 1.0f))
		return getOmniCapTileBounds(center_px_x, theta0, cos_theta0, fminf(cap_gamma, fmaxf(G, 1e-6f)), W, H, grid);

	OmniTileBounds bounds;
	clearOmniTileBounds(bounds);
	const float t0 = fabsf(theta0);
	const float st0 = sinf(t0);
	const float t_hi = t0 + N;
	const float t_lo = fmaxf(t0 - G, asinf(clampf(st0 * cosf(G) - cos_theta0 * sinf(N), -1.f, 1.f)));
	const bool reaches_pole = t_hi >= 0.5f * pi;
	// Intersect the elevation band with the baseline cap (Sec. 3.5).
	const float th_max = fminf(theta0 >= 0.f ? fminf(t_hi, 0.5f * pi) : -t_lo, clampf(theta0 + cap_gamma, -0.5f * pi, 0.5f * pi));
	const float th_min = fmaxf(theta0 >= 0.f ? t_lo : -fminf(t_hi, 0.5f * pi), clampf(theta0 - cap_gamma, -0.5f * pi, 0.5f * pi));
	const float y_min = (0.5f - th_max / pi) * (float)H;
	const float y_max = (0.5f - th_min / pi) * (float)H;

	float lon_delta = pi;
	if (!reaches_pole)
	{
		// Longitude bound of the circumscribed cap.
		if (t0 + G < 0.5f * pi)
			lon_delta = asinf(fminf(1.f, sinf(G) / fmaxf(cos_theta0, 1e-6f)));
		// Require the support to stay within 90 degrees of mean longitude (Eq. (20)).
		const float t_ext = fmaxf(t_hi, -t_lo);
		if (cosf(G) * cos_theta0 - sinf(N) * st0 > 0.f && t_ext < 0.5f * pi)
		{
			const float r = sinf(E) / cosf(t_ext);
			if (r < 1.f)
				lon_delta = fminf(lon_delta, asinf(r));
		}
	}
	// Intersect the longitude interval with the baseline cap.
	const bool cap_pole = t0 + cap_gamma >= 0.5f * pi;
	if (!cap_pole)
	{
		const float lon_cap = asinf(clampf(sinf(cap_gamma) / fmaxf(cos_theta0, 1.0e-6f), -1.0f, 1.0f));
		if (isFinite(lon_cap))
			lon_delta = fminf(lon_delta, lon_cap);
	}
	float center_x = fmodf(center_px_x, (float)W);
	if (center_x < 0.0f)
		center_x += (float)W;
	// Match the baseline cap's arithmetic at tile boundaries.
	const float x_delta = lon_delta * (float)W / two_pi;
	if (x_delta >= 0.5f * (float)W)
	{
		getRectFromPixelBounds(0.0f, (float)W - 1.0f, y_min, y_max, bounds.rect_min0, bounds.rect_max0, grid);
		bounds.rect_count = ((bounds.rect_max0.x - bounds.rect_min0.x) * (bounds.rect_max0.y - bounds.rect_min0.y)) > 0 ? 1 : 0;
		return bounds;
	}
	const float x_min = center_x - x_delta, x_max = center_x + x_delta;
	if (x_min < 0.0f)
	{
		getRectFromPixelBounds(x_min + (float)W, (float)W - 1.0f, y_min, y_max, bounds.rect_min0, bounds.rect_max0, grid);
		getRectFromPixelBounds(0.0f, x_max, y_min, y_max, bounds.rect_min1, bounds.rect_max1, grid);
		bounds.rect_count = 2;
	}
	else if (x_max >= (float)W)
	{
		getRectFromPixelBounds(x_min, (float)W - 1.0f, y_min, y_max, bounds.rect_min0, bounds.rect_max0, grid);
		getRectFromPixelBounds(0.0f, x_max - (float)W, y_min, y_max, bounds.rect_min1, bounds.rect_max1, grid);
		bounds.rect_count = 2;
	}
	else
	{
		getRectFromPixelBounds(x_min, x_max, y_min, y_max, bounds.rect_min0, bounds.rect_max0, grid);
		bounds.rect_count = ((bounds.rect_max0.x - bounds.rect_min0.x) * (bounds.rect_max0.y - bounds.rect_min0.y)) > 0 ? 1 : 0;
	}

	// Row refinement uses east/north coordinates, with v_n = -d_y / ky (Eq. (16)).
	bounds.rows_valid = 1;
	{
		uint2 mn, mx;
		getRectFromPixelBounds(0.0f, 0.0f, y_min, y_max, mn, mx, grid);
		bounds.rows = { mn.y, mx.y };
	}
	bounds.center_x = center_x;
	bounds.s0 = sinf(theta0);
	bounds.c0 = cos_theta0;
	bounds.See = E * E;
	bounds.Sen = -rho * rho * cov.y / (kx * ky);
	bounds.Snn = N * N;
	bounds.cosG = cosf(G);
	bounds.sincG = sinf(G) / G;
	bounds.N = N;
	return bounds;
}

// Unwrapped column interval for a tile row (Appendix B.4).
// Keep this out of line so tile counting and key emission use the same code.
static __device__ __noinline__ bool omniRowPixelInterval(const OmniTileBounds b, const int ty, const int W, const int H, float& xl, float& xh)
{
	const float pi = 3.14159265358979323846f;
	const float two_pi = 6.28318530717958647692f;
	const int y0 = ty * BLOCK_Y;
	const int y1 = min(y0 + BLOCK_Y - 1, H - 1);
	const float th_hi = (0.5f - (float)y0 / (float)H) * pi;
	const float th_lo = (0.5f - (float)y1 / (float)H) * pi;
	const float eps = 1.0e-6f;

	// North range within the row (Eqs. (104) and (105)).
	const float sC_max = fmaxf(b.s0, b.s0 * b.cosG), sC_min = fminf(b.s0, b.s0 * b.cosG);
	const float w_lo = (sinf(th_lo) - sC_max) / b.c0 - eps;
	const float w_hi = (sinf(th_hi) - sC_min) / b.c0 + eps;
	const float na = fmaxf(w_lo >= 0.f ? w_lo : w_lo / b.sincG, -b.N);
	const float nb = fminf(w_hi > 0.f ? w_hi / b.sincG : w_hi, b.N);
	if (na > nb)
		return false;

	// East extrema of the ellipse slice (Eq. (109)).
	const float reg = b.Sen / b.Snn;
	const float cvar = fmaxf(0.f, b.See - b.Sen * reg);
	const float vstar = b.Sen * rsqrtf(b.See);
	const float n_e = clampf(vstar, na, nb), n_w = clampf(-vstar, na, nb);
	const float eb = reg * n_e + sqrtf(fmaxf(0.f, (1.f - n_e * n_e / b.Snn) * cvar));
	const float ea = reg * n_w - sqrtf(fmaxf(0.f, (1.f - n_w * n_w / b.Snn) * cvar));

	// Numerator and denominator bounds (Eqs. (111), (113), and (114)).
	const float pa = fminf(ea, ea * b.sincG), pb = fmaxf(eb, eb * b.sincG);
	const float sinN = sinf(b.N);
	const float za = fmaxf(w_lo, -sinN), zb = fminf(w_hi, sinN);
	const float zs_lo = fminf(za * b.s0, zb * b.s0), zs_hi = fmaxf(za * b.s0, zb * b.s0);
	const float Da = b.c0 * b.cosG - zs_hi, Db = b.c0 - zs_lo;

	// Convert the slice to longitude bounds (Eq. (115)).
	float lo = -pi, hi = pi;
	if (Da > 0.f)
	{
		hi = atanf(pb / (pb >= 0.f ? Da : Db));
		lo = atanf(pa / (pa >= 0.f ? Db : Da));
	}
	const float kx = (float)W / two_pi;
	xl = b.center_x + lo * kx - 0.05f;
	xh = b.center_x + hi * kx + 0.05f;
	if (!(isFinite(xl) && isFinite(xh)))
	{
		xl = b.center_x - (float)W;
		xh = b.center_x + (float)W;
	}
	return true;
}

// Wrap a column interval at the seam and return half-open tile ranges.
__forceinline__ __device__ int omniRowPieces(const float l, const float h, const int W, dim3 grid, uint2 piece[2])
{
	const float Wf = (float)W;
	uint2 mn, mx;
	int n = 0;
	auto add = [&](float a, float c) {
		getRectFromPixelBounds(a, c, 0.0f, 0.0f, mn, mx, grid);
		if (mx.x > mn.x)
			piece[n++] = { mn.x, mx.x };
	};
	if (h - l >= Wf)
		add(0.0f, Wf - 1.0f);
	else if (h < 0.0f)
		add(l + Wf, h + Wf);
	else if (l < 0.0f)
	{
		add(l + Wf, Wf - 1.0f);
		add(0.0f, h);
	}
	else if (l >= Wf)
		add(l - Wf, h - Wf);
	else if (h >= Wf)
	{
		add(l, Wf - 1.0f);
		add(0.0f, h - Wf);
	}
	else
		add(l, h);
	return n;
}

// Intersect the row interval and rectangles in tile indices (Appendix B.5).
__forceinline__ __device__ int getOmniRowTiles(const OmniTileBounds b, const int ty, const int W, const int H, dim3 grid, uint2 out[4])
{
	float xl, xh;
	uint2 rp[2];
	if (!omniRowPixelInterval(b, ty, W, H, xl, xh))
		return 0;
	const int nr = omniRowPieces(xl, xh, W, grid, rp);
	int n = 0;
	for (int i = 0; i < nr; i++)
		for (int r = 0; r < b.rect_count; r++)
		{
			const uint2 mn = r == 0 ? b.rect_min0 : b.rect_min1;
			const uint2 mx = r == 0 ? b.rect_max0 : b.rect_max1;
			const uint32_t lo = max(rp[i].x, mn.x), hi = min(rp[i].y, mx.x);
			if (hi > lo)
				out[n++] = { lo, hi };
		}
	return n;
}

__forceinline__ __device__ uint32_t getOmniRowTileCount(const OmniTileBounds bounds, const int W, const int H, dim3 grid)
{
	uint32_t count = 0;
	for (int ty = bounds.rows.x; ty < bounds.rows.y; ty++)
	{
		uint2 piece[4];
		const int n = getOmniRowTiles(bounds, ty, W, H, grid, piece);
		for (int k = 0; k < n; k++)
			count += piece[k].y - piece[k].x;
	}
	return count;
}

__forceinline__ __device__ uint32_t getOmniTileBoundsTileCount(const OmniTileBounds bounds)
{
	uint32_t count = 0;
	if (bounds.rect_count > 0)
		count += (bounds.rect_max0.y - bounds.rect_min0.y) * (bounds.rect_max0.x - bounds.rect_min0.x);
	if (bounds.rect_count > 1)
		count += (bounds.rect_max1.y - bounds.rect_min1.y) * (bounds.rect_max1.x - bounds.rect_min1.x);
	return count;
}

__forceinline__ __device__ float3 transformPoint4x3(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
	};
	return transformed;
}

__forceinline__ __device__ float4 transformPoint4x4(const float3& p, const float* matrix)
{
	float4 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
		matrix[3] * p.x + matrix[7] * p.y + matrix[11] * p.z + matrix[15]
	};
	return transformed;
}

__forceinline__ __device__ float3 transformVec4x3(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z,
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z,
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z,
	};
	return transformed;
}

__forceinline__ __device__ float3 transformVec4x3Transpose(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[1] * p.y + matrix[2] * p.z,
		matrix[4] * p.x + matrix[5] * p.y + matrix[6] * p.z,
		matrix[8] * p.x + matrix[9] * p.y + matrix[10] * p.z,
	};
	return transformed;
}

__forceinline__ __device__ float dnormvdz(float3 v, float3 dv)
{
	float sum2 = v.x * v.x + v.y * v.y + v.z * v.z;
	float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);
	float dnormvdz = (-v.x * v.z * dv.x - v.y * v.z * dv.y + (sum2 - v.z * v.z) * dv.z) * invsum32;
	return dnormvdz;
}

__forceinline__ __device__ float3 dnormvdv(float3 v, float3 dv)
{
	float sum2 = v.x * v.x + v.y * v.y + v.z * v.z;
	float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);

	float3 dnormvdv;
	dnormvdv.x = ((+sum2 - v.x * v.x) * dv.x - v.y * v.x * dv.y - v.z * v.x * dv.z) * invsum32;
	dnormvdv.y = (-v.x * v.y * dv.x + (sum2 - v.y * v.y) * dv.y - v.z * v.y * dv.z) * invsum32;
	dnormvdv.z = (-v.x * v.z * dv.x - v.y * v.z * dv.y + (sum2 - v.z * v.z) * dv.z) * invsum32;
	return dnormvdv;
}

__forceinline__ __device__ float4 dnormvdv(float4 v, float4 dv)
{
	float sum2 = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
	float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);

	float4 vdv = { v.x * dv.x, v.y * dv.y, v.z * dv.z, v.w * dv.w };
	float vdv_sum = vdv.x + vdv.y + vdv.z + vdv.w;
	float4 dnormvdv;
	dnormvdv.x = ((sum2 - v.x * v.x) * dv.x - v.x * (vdv_sum - vdv.x)) * invsum32;
	dnormvdv.y = ((sum2 - v.y * v.y) * dv.y - v.y * (vdv_sum - vdv.y)) * invsum32;
	dnormvdv.z = ((sum2 - v.z * v.z) * dv.z - v.z * (vdv_sum - vdv.z)) * invsum32;
	dnormvdv.w = ((sum2 - v.w * v.w) * dv.w - v.w * (vdv_sum - vdv.w)) * invsum32;
	return dnormvdv;
}

__forceinline__ __device__ float sigmoid(float x)
{
	return 1.0f / (1.0f + expf(-x));
}

__forceinline__ __device__ bool in_sphere(int idx,
	const float* orig_points,
	const float* viewmatrix,
	bool prefiltered,
	float3& p_view)
{
	float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };
	p_view = transformPoint4x3(p_orig, viewmatrix);

	float dist = sqrt(p_view.x*p_view.x + p_view.y*p_view.y + p_view.z*p_view.z)+0.0000001f;

	if (dist <= 0.2f)
	{
		if (prefiltered)
		{
			printf("Point is filtered although prefiltered is set. This shouldn't happen!");
			__trap();
		}
		return false;
	}
	return true;
}


#define CHECK_CUDA(A, debug) \
A; if(debug) { \
auto ret = cudaDeviceSynchronize(); \
if (ret != cudaSuccess) { \
std::cerr << "\n[CUDA ERROR] in " << __FILE__ << "\nLine " << __LINE__ << ": " << cudaGetErrorString(ret); \
throw std::runtime_error(cudaGetErrorString(ret)); \
} \
}

#endif
