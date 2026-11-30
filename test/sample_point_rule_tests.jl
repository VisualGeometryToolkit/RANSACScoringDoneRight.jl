# R22: contract test — the sample-point rule of the scoring contract (the Student-t `score!` from residuals, `best_pool_model!` on a scorer's `scoring_workspace`; every family under `test_scoring_contract` with a minimal sample)
# The minimal-sample rule, one for every scorer: a model's minimal-sample points
# are fit exactly by construction and carry no information. They enter at ZERO
# residual (`zero_sample!`, whatever was stored for them) and the model's `m`
# dof are subtracted. Each scorer is checked against the same problem with the
# sample points REMOVED:
#   * the marginal (its `score!` from residuals) and the predictive marginal
#     (`score_sq_residuals!`) at model_dof = m score exactly what they score on
#     the n − m remaining points at model_dof = 0 — ν = dg·(k − m) and the
#     outlier count n − k agree term by term;
#   * a loss-width family's pool score at a loss width (its `score!`, hence
#     `best_pool_model!`, and Core's exact grid selection) is Σ over the remaining points plus
#     the model-independent constant m·q(0), so the sample points never change a
#     ranking;
#   * in every scorer the stored values at the sample indices are ignored.

@testitem "sample_point_rule" setup = [PoolFixtures, LineProblems] begin
    using VisualGeometryToolkitCore: StudentTUniformScoring, Predictive, FlatLabelPrior, label_prior, scoring_workspace, score!, inlier_count, score_sq_residuals!, JeffreysPrior, IGPrior   # the Student-t scorer (Core's)
    using Test, Random, StaticArrays
    import VisualGeometryToolkitCore as VGC
    using RANSACScoringDoneRight
    using VisualGeometryToolkitCore: AbstractConstraintProblem, JeffreysPrior, IGPrior, RansacScoring, MsacScoring,
        residual_quality, best_pool_model!, scoring_workspace, codimension, with_width, LossWidth, test_scoring_contract
    using VisualGeometryToolkitCore.Pools: num_points

    # A scalar-constraint problem: rᵢ = xᵢ − 0.6θ₁ − 0.8θ₂ (LineProblems).

    rng = MersenneTwister(71)
    n, m, halfwidth = 60, 4, 6.0
    r = [rand(rng) < 0.6 ? 0.3 * randn(rng) : 12 * (rand(rng) - 0.5) for _ in 1:n]
    S = sort(randperm(rng, n)[1:m]); rest = setdiff(1:n, S)
    r_junk = copy(r); r_junk[S] .= 50 .* rand(rng, m)       # stored sample values: ignored

    @testset "marginal: zero residual, m dof subtracted" begin
        for prior in (JeffreysPrior(), IGPrior(2.0, 0.5))
            s_m = StudentTUniformScoring(m, halfwidth; scale_prior = prior, label_prior = FlatLabelPrior()); s_0 = StudentTUniformScoring(0, halfwidth; scale_prior = prior, label_prior = FlatLabelPrior())
            sws = scoring_workspace(s_m, n, 1); q = zeros(n)
            S_m, k_m = (score!(sws, s_m, q, r, n; sample = S), inlier_count(s_m, sws))
            @test all(q[S] .== 0)
            S_j, k_j = (score!(sws, s_m, q, r_junk, n; sample = S), inlier_count(s_m, sws))
            @test (S_j, k_j) == (S_m, k_m)
            nr = n - m
            sws0 = scoring_workspace(s_0, nr, 1); q0 = zeros(nr)
            S_0, k_0 = (score!(sws0, s_0, q0, r[rest], nr), inlier_count(s_0, sws0))
            @test S_m ≈ S_0 rtol = 1e-12
            @test k_m == k_0 + m
        end
    end

    @testset "predictive marginal: zero residual and penalty, m dof subtracted" begin
        Σ̃ = SMatrix{2,2,Float64,4}(2e-3, 3e-4, 3e-4, 1e-3)
        θ = SVector(0.1, -0.2)
        s_m = StudentTUniformScoring{Predictive}(m, halfwidth; codimension = 1, scale_prior = JeffreysPrior(), label_prior = FlatLabelPrior())
        s_0 = StudentTUniformScoring{Predictive}(0, halfwidth; codimension = 1, scale_prior = JeffreysPrior(), label_prior = FlatLabelPrior())
        sws = scoring_workspace(s_m, n, 1); q = zeros(n)
        S_m, k_m = score_sq_residuals!(sws, q, s_m, LineProblem(r), θ, Σ̃, S, n)
        @test all(q[S] .== 0) && all(sws.penalties[S] .== 0)
        @test score_sq_residuals!(sws, q, s_m, LineProblem(r_junk), θ, Σ̃, S, n) == (S_m, k_m)
        nr = n - m
        sws0 = scoring_workspace(s_0, nr, 1); q0 = zeros(nr)
        S_0, k_0 = score_sq_residuals!(sws0, q0, s_0, LineProblem(r[rest]), θ, Σ̃, nothing, nr)
        @test S_m ≈ S_0 rtol = 1e-10
        @test k_m == k_0 + m
    end

    @testset "loss-width families and pool scorers: sample points add only the constant m·q(0)" begin
        M = 6
        D = mixture_residuals(rng, n, M)
        SI = reduce(hcat, [sort(randperm(rng, n)[1:m]) for _ in 1:M])
        pair = identity_pool(D; sample_indices = SI, errors_r = rand(rng, M), errors_t = zeros(M))
        Dj = copy(D); for j in 1:M; Dj[SI[:, j], j] .= 100 .* rand(rng, Float32, m); end
        pair_j = identity_pool(Dj; sample_indices = SI, errors_r = pair.errors_r, errors_t = pair.errors_t)
        for sc in (RansacScoring(), MsacScoring(), MlesacScoring(), MagsacScoring(),
                   WelschCostScoring(), SmoothTLSScoring(), GemanScoring()), loss_width in (0.5, 2.0, 6.0)
            q0 = residual_quality(sc, 0.0, loss_width)
            for j in 1:M
                others = setdiff(1:n, SI[:, j])
                ref = sum(i -> (d = D[i, j]; isfinite(d) ? residual_quality(sc, Float64(d * d), loss_width) : 0.0), others)
                @test model_score(sc, pair, D, j, loss_width) - m * q0 ≈ ref rtol = 1e-12 atol = 1e-12
                @test model_score(sc, pair_j, Dj, j, loss_width) ≈ model_score(sc, pair, D, j, loss_width) rtol = 1e-12
            end
            scorer = with_width(sc, LossWidth(loss_width))
            test_scoring_contract(scorer, D[:, 1]; sample = SI[:, 1])   # the contract holds with the minimal sample stated
            @test best_pool_model!(scoring_workspace(scorer, num_points(pair_j), codimension(scorer)), scorer, pair_j, Dj) == best_pool_model!(scoring_workspace(scorer, num_points(pair), codimension(scorer)), scorer, pair, D)
        end
        sm = StudentTUniformScoring(m, halfwidth; scale_prior = JeffreysPrior(), label_prior = FlatLabelPrior())
        @test best_pool_model!(scoring_workspace(sm, num_points(pair_j), codimension(sm)), sm, pair_j, Dj) == best_pool_model!(scoring_workspace(sm, num_points(pair), codimension(sm)), sm, pair, D)
    end
end
