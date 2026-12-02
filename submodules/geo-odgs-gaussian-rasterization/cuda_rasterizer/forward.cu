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

#include "forward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

__device__ glm::vec3 computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3* means, glm::vec3 campos, const float* shs, const float* shs_rest, bool* clamped)
{
	// The implementation is loosely based on code for
	// "Differentiable Point-Based Radiance Fields for
	// Efficient View Synthesis" by Zhang et al. (2022)
	glm::vec3 pos = means[idx];
	glm::vec3 dir = pos - campos;
	dir = dir / glm::length(dir);

	// DC and higher-order SH coefficients use separate tensors.
	const glm::vec3 sh0 = ((const glm::vec3*)shs)[idx];
	const glm::vec3* r = ((const glm::vec3*)shs_rest) + idx * (max_coeffs - 1);
	glm::vec3 result = SH_C0 * sh0;

	if (deg > 0)
	{
		float x = dir.x;
		float y = dir.y;
		float z = dir.z;
		result = result - SH_C1 * y * r[0] + SH_C1 * z * r[1] - SH_C1 * x * r[2];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;
			result = result +
				SH_C2[0] * xy * r[3] +
				SH_C2[1] * yz * r[4] +
				SH_C2[2] * (2.0f * zz - xx - yy) * r[5] +
				SH_C2[3] * xz * r[6] +
				SH_C2[4] * (xx - yy) * r[7];

			if (deg > 2)
			{
				result = result +
					SH_C3[0] * y * (3.0f * xx - yy) * r[8] +
					SH_C3[1] * xy * z * r[9] +
					SH_C3[2] * y * (4.0f * zz - xx - yy) * r[10] +
					SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * r[11] +
					SH_C3[4] * x * (4.0f * zz - xx - yy) * r[12] +
					SH_C3[5] * z * (xx - yy) * r[13] +
					SH_C3[6] * x * (xx - 3.0f * yy) * r[14];
			}
		}
	}
	result += 0.5f;

	// Save the clamp mask for the backward pass.
	clamped[3 * idx + 0] = (result.x < 0);
	clamped[3 * idx + 1] = (result.y < 0);
	clamped[3 * idx + 2] = (result.z < 0);
	return glm::max(result, 0.0f);
}

// Tangent-plane covariance with ERP-scaled low-pass filtering (Eqs. (6) and (7)).
__device__ float3 computeTangentCov2D(
	const float3 ex,
	const float3 ey,
	const float cos_theta0,
	const float inv_r,
	const float* cov3D,
	const float* viewmatrix)
{
	const float3 j0 = mul3(transformVec4x3Transpose(ex, viewmatrix), inv_r);
	const float3 j1 = mul3(transformVec4x3Transpose(ey, viewmatrix), inv_r);

	// The 3D covariance is packed as its upper triangle.
	const float3 Sj0 = {
		cov3D[0] * j0.x + cov3D[1] * j0.y + cov3D[2] * j0.z,
		cov3D[1] * j0.x + cov3D[3] * j0.y + cov3D[4] * j0.z,
		cov3D[2] * j0.x + cov3D[4] * j0.y + cov3D[5] * j0.z
	};
	const float3 Sj1 = {
		cov3D[0] * j1.x + cov3D[1] * j1.y + cov3D[2] * j1.z,
		cov3D[1] * j1.x + cov3D[3] * j1.y + cov3D[4] * j1.z,
		cov3D[2] * j1.x + cov3D[4] * j1.y + cov3D[5] * j1.z
	};

	return {
		dot3(j0, Sj0) + 0.3f * cos_theta0 * cos_theta0,
		dot3(j0, Sj1),
		dot3(j1, Sj1) + 0.3f
	};
}

__device__ void computeCov3D(const glm::vec3 scale, float mod, const glm::vec4 rot, float* cov3D)
{
	glm::mat3 S = glm::mat3(1.0f);
	S[0][0] = mod * scale.x;
	S[1][1] = mod * scale.y;
	S[2][2] = mod * scale.z;

	glm::vec4 q = rot;
	float r = q.x;
	float x = q.y;
	float y = q.z;
	float z = q.w;

	glm::mat3 R = glm::mat3(
		1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
		2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
		2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
	);

	glm::mat3 M = S * R;

	glm::mat3 Sigma = glm::transpose(M) * M;

	// Pack the symmetric covariance's upper triangle.
	cov3D[0] = Sigma[0][0];
	cov3D[1] = Sigma[0][1];
	cov3D[2] = Sigma[0][2];
	cov3D[3] = Sigma[1][1];
	cov3D[4] = Sigma[1][2];
	cov3D[5] = Sigma[2][2];
}

template<int C>
__global__ void preprocessCUDA(int P, int D, int M,
	const float* orig_points,
	const glm::vec3* scales,
	const float scale_modifier,
	const glm::vec4* rotations,
	const float* opacities,
	const float* shs,
	const float* shs_rest,
	bool* clamped,
	const float* cov3D_precomp,
	const float* colors_precomp,
	const float* viewmatrix,
	const glm::vec3* cam_pos,
	const int W, int H,
	int* radii,
	float* psi,
	float* lat,
	float* lon,
	OmniTangentFrame* frames,
	OmniTileBounds* stored_tile_bounds,
	float* depths,
	float* cov3Ds,
	float* rgb,
	float4* conic_opacity,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P)
		return;

	// Zero radius marks a culled Gaussian.
	radii[idx] = 0;
	tiles_touched[idx] = 0;

	float3 p_view;
	if (!in_sphere(idx, orig_points, viewmatrix, prefiltered, p_view))
		return;

	const OmniTangentGeom geom = makeOmniTangentGeom(p_view);
	const float my_lat = atan2f(-p_view.y, geom.r_xz);
	const float my_lon = atan2f(p_view.x, p_view.z);
	const float2 point_image = { (my_lon / (float)M_PI + 1.0f) * W / 2.0f, (0.5f - my_lat / (float)M_PI) * H };

	const float* cov3D;
	if (cov3D_precomp != nullptr)
	{
		cov3D = cov3D_precomp + idx * 6;
	}
	else
	{
		computeCov3D(scales[idx], scale_modifier, rotations[idx], cov3Ds + idx * 6);
		cov3D = cov3Ds + idx * 6;
	}

	// Scale the tangent basis (Eq. (4)).
	const float pi = 3.14159265358979323846f;
	const float two_pi = 6.28318530717958647692f;
	const float3 ex = mul3(geom.e_phi, (float)W / two_pi);
	const float3 ey = mul3(geom.e_theta, -(float)H / pi);
	float3 cov = computeTangentCov2D(ex, ey, geom.cos_theta0, 1.0f / geom.r, cov3D, viewmatrix);

	float det = (cov.x * cov.z - cov.y * cov.y);
	if (det == 0.0f)
		return;
	float det_inv = 1.f / det;
	float3 conic = { cov.z * det_inv, -cov.y * det_inv, cov.x * det_inv };

	float mid = 0.5f * (cov.x + cov.z);
	float lambda1 = mid + sqrt(max(0.1f, mid * mid - det));
	float lambda2 = mid - sqrt(max(0.1f, mid * mid - det));
	int my_radius = (int)ceil(3.f * sqrt(max(lambda1, lambda2)));
	float my_psi = 0.5f * atan2(2*cov.y, cov.x - cov.z);

	// Convert the three-sigma radius to an angular bound (Eq. (8)).
	const float gamma_max = (float)my_radius * fmaxf(two_pi / (float)W, pi / (float)H);
	OmniTileBounds tile_bounds = getOmniCapTileBounds(point_image.x, my_lat, geom.cos_theta0, gamma_max, W, H, grid);
	if (getOmniTileBoundsTileCount(tile_bounds) == 0)
		return;

	// Use opacity-aware tiles for rendering and baseline-cap visibility for densification (Sec. 3.5).
	const float tau = omniSupportTau(opacities[idx]);
	clearOmniTileBounds(tile_bounds);
	if (tau > 0.0f)
		tile_bounds = getOmniEllipseTileBounds(point_image.x, my_lat, geom.cos_theta0, cov, sqrtf(tau) * 1.001f, gamma_max, W, H, grid);
	stored_tile_bounds[idx] = tile_bounds;
	const uint32_t tile_count = getOmniTileBoundsTileCount(tile_bounds);

	if (colors_precomp == nullptr)
	{
		glm::vec3 result = computeColorFromSH(idx, D, M, (glm::vec3*)orig_points, *cam_pos, shs, shs_rest, clamped);
		rgb[idx * C + 0] = result.x;
		rgb[idx * C + 1] = result.y;
		rgb[idx * C + 2] = result.z;
	}

	lat[idx] = my_lat;
	lon[idx] = my_lon;
	psi[idx] = my_psi;
	depths[idx] = geom.r;
	radii[idx] = my_radius;
	frames[idx] = makeOmniTangentFrame(geom, W, H, geom.r, tau);
	conic_opacity[idx] = { conic.x, conic.y, conic.z, opacities[idx] };
	tiles_touched[idx] = tile_count;
}

// One block per tile, one pixel per thread.
template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	int W, int H,
	const OmniTangentFrame* __restrict__ frames,
	const float* __restrict__ features,
	const float4* __restrict__ conic_opacity,
	float* __restrict__ final_T,
	uint32_t* __restrict__ n_contrib,
	const float* __restrict__ bg_color,
	float* __restrict__ out_color,
	float* __restrict__ out_depth,
	float* __restrict__ out_acc)
{
	auto block = cg::this_thread_block();
	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	uint32_t pix_id = W * pix.y + pix.x;
	float2 pixf = { (float)pix.x, (float)pix.y };
	// Reuse the pixel ray for every Gaussian in the tile.
	const float3 u = pixelRayDirection(pixf, W, H);

	bool inside = pix.x < W && pix.y < H;
	// Out-of-bounds threads still participate in shared loads.
	bool done = !inside;

	uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
	int toDo = range.y - range.x;

	__shared__ int collected_id[BLOCK_SIZE];
	__shared__ OmniTangentFrame collected_frame[BLOCK_SIZE];
	__shared__ float4 collected_conic_opacity[BLOCK_SIZE];

	float T = 1.0f;
	uint32_t contributor = 0;
	uint32_t last_contributor = 0;
	float C[CHANNELS] = { 0 };
	float D = { 0 };
    float A = { 0 };

	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		int num_done = __syncthreads_count(done);
		if (num_done == BLOCK_SIZE)
			break;

		// Cooperatively load a batch into shared memory.
		int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			int coll_id = point_list[range.x + progress];
			collected_id[block.thread_rank()] = coll_id;
			collected_frame[block.thread_rank()] = frames[coll_id];
			collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
		}
		block.sync();

		for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
		{
			contributor++;

			// Apply the squared log-map scale to the quadratic form (Eq. (5)).
			const OmniTangentFrame f = collected_frame[j];
			const float q = u.x * f.u0_st.x + u.y * f.u0_st.y + u.z * f.u0_st.z;
			if (!(q > OMNI_Q_CUTOFF))
				continue;
			const float qc = fminf(q, OMNI_Q_MAX);
			const float dx = u.x * f.ex_ct.x + u.y * f.ex_ct.y + u.z * f.ex_ct.z;
			const float dy = u.x * f.ey_d.x + u.y * f.ey_d.y + u.z * f.ey_d.z;
			float4 con_o = collected_conic_opacity[j];
			if (omniOrthoReject(con_o, dx, dy, f.u0_st.w))
				continue;
			const float a2 = omniLogMapAlpha2(qc);

			// Resample using conic matrix (cf. "Surface
			// Splatting" by Zwicker et al., 2001)
			float power = -0.5f * a2 * (con_o.x * dx * dx + con_o.z * dy * dy) - a2 * con_o.y * dx * dy;
			if (power > 0.0f)
				continue;

			// Eq. (2) in 3D Gaussian Splatting. Clamp alpha before blending.
			float alpha = min(0.99f, con_o.w * exp(power));
			if (alpha < 1.0f / 255.0f)
				continue;
			float test_T = T * (1 - alpha);
			if (test_T < 0.0001f)
			{
				done = true;
				continue;
			}

			// Eq. (3) from 3D Gaussian splatting paper.
			for (int ch = 0; ch < CHANNELS; ch++)
				C[ch] += features[collected_id[j] * CHANNELS + ch] * alpha * T;
			D += f.ey_d.w * alpha * T;
			A += alpha * T;
			T = test_T;

			// The backward pass starts at the last contributing Gaussian.
			last_contributor = contributor;
		}
	}

	if (inside)
	{
		final_T[pix_id] = T;
		n_contrib[pix_id] = last_contributor;
		for (int ch = 0; ch < CHANNELS; ch++)
			out_color[ch * H * W + pix_id] = C[ch] + T * bg_color[ch];
        out_depth[pix_id] = D;
        out_acc[pix_id] = A;
	}
}

void FORWARD::render(
	const dim3 grid, dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	int W, int H,
	const OmniTangentFrame* frames,
	const float* colors,
	const float4* conic_opacity,
	float* final_T,
	uint32_t* n_contrib,
	const float* bg_color,
	float* out_color,
	float* out_depth,
    float* out_acc)
{
	renderCUDA<NUM_CHANNELS> << <grid, block >> > (
		ranges,
		point_list,
		W, H,
		frames,
		colors,
		conic_opacity,
		final_T,
		n_contrib,
		bg_color,
		out_color,
		out_depth,
		out_acc);
}

void FORWARD::preprocess(int P, int D, int M,
	const float* means3D,
	const glm::vec3* scales,
	const float scale_modifier,
	const glm::vec4* rotations,
	const float* opacities,
	const float* shs,
	const float* shs_rest,
	bool* clamped,
	const float* cov3D_precomp,
	const float* colors_precomp,
	const float* viewmatrix,
	const glm::vec3* cam_pos,
	const int W, int H,
	int* radii,
	float* psi,
	float* lat,
	float* lon,
	OmniTangentFrame* frames,
	OmniTileBounds* tile_bounds,
	float* depths,
	float* cov3Ds,
	float* rgb,
	float4* conic_opacity,
	const dim3 grid,
	uint32_t* tiles_touched,
	bool prefiltered)
{
	preprocessCUDA<NUM_CHANNELS> << <(P + 255) / 256, 256 >> > (
		P, D, M,
		means3D,
		scales,
		scale_modifier,
		rotations,
		opacities,
		shs,
		shs_rest,
		clamped,
		cov3D_precomp,
		colors_precomp,
		viewmatrix,
		cam_pos,
		W, H,
		radii,
		psi,
		lat,
		lon,
		frames,
		tile_bounds,
		depths,
		cov3Ds,
		rgb,
		conic_opacity,
		grid,
		tiles_touched,
		prefiltered
		);
}
