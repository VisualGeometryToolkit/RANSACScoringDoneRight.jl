# R22: contract test — the Student-t scorer's workspace on the problem protocol's whitened residuals (`scoring_workspace`; `test_scoring_contract`)
# The scorers read the problem protocol's whitened residuals: a DEGENERATE
# correspondence (VisualGeometryToolkitCore's one Sampson degeneracy rule — residual 0
# when the constraint vanishes, ±Inf otherwise) reaches the sweep as an outlier,
# and the covariance-given predictive scorer reports the SAME distances
# `mahalanobis_distances!` writes (`≥ 0`; it wrote the signed residual until
# 0.5.0). The protocol itself (`whitened_residual`, `mahalanobis_distance`,
# `residual_context`, the rounding scale) is VisualGeometryToolkitCore's and is tested
# there (constraint_problem_tests.jl).

@testitem "whitened_residuals" setup = [LineProblems] begin
    using VisualGeometryToolkitCore: StudentTUniformScoring, Predictive, FlatLabelPrior, label_prior, scoring_workspace, test_scoring_contract, sweep_order, penalties, score_sq_residuals!, JeffreysPrior   # the Student-t scorer (Core's)
    using Test, StaticArrays, LinearAlgebra
    import VisualGeometryToolkitCore as VGC
    using VisualGeometryToolkitCore: AbstractConstraintProblem
    using RANSACScoringDoneRight

    # A problem that IS its list of constraint tuples (g, ∂ₓg, ∂_θg).
    struct _CDProblem{C} <: AbstractConstraintProblem
        cds::Vector{C}
    end
    VGC.data_size(p::_CDProblem) = length(p.cds)
    VGC.constraint_with_jacobians(p::_CDProblem, _model, i::Int) = p.cds[i]
    VGC.solver_covariance(::_CDProblem, _model, ::AbstractVector{Int}) = SOLVER_COVARIANCE

    # one scalar constraint tuple (g, ∂ₓg, ∂_θg): the point gradient `gx` (zero: degenerate), a fixed ∂_θg
    gx1, gx0, gθ = SVector(0.6, 0.8), SVector(0.0, 0.0), SVector(1.0, 2.0)

    # The epipolar constraint of VGC's FundMat at each pair, with the model's
    # rounding scale supplied through the problem's `constraint_rounding_scale` hook.
    struct _FRProblem <: AbstractConstraintProblem
        cs::Vector{Pair{SVector{2,Float64},SVector{2,Float64}}}
    end
    VGC.data_size(p::_FRProblem) = length(p.cs)
    function VGC.constraint_with_jacobians(p::_FRProblem, F, i::Int)
        u, v = p.cs[i]
        return VGC.constraint_with_jacobians(F, u, v)
    end
    function VGC.constraint_rounding_scale(p::_FRProblem, F, i::Int)
        u, v = p.cs[i]
        return VGC.constraint_rounding_scale(F, u, v)
    end

    @testset "the sweeps read a degenerate point as an outlier" begin
        n = 12
        cds = [(0.01 * i, gx1, gθ) for i in 1:n]
        cds[5] = (0.02, gx0, gθ)            # degenerate, unsatisfied
        cds[n] = (3.0, gx1, gθ)            # an ordinary outlier
        p = _CDProblem(cds)

        s = StudentTUniformScoring(2, 5.0; scale_prior = JeffreysPrior(), label_prior = FlatLabelPrior())
        test_scoring_contract(s, [0.01 * i for i in 1:n])
        sws = scoring_workspace(s, n, 1); q = zeros(n)
        S, k = score_sq_residuals!(sws, q, s, p, nothing, n)
        @test q[5] === Inf
        @test isfinite(S)
        @test !(5 in sweep_order(sws)[1:k])
        @test k == n - 2                                 # both outliers out

        # predictive: whitened_constraint_rows' zero rows give V = 1, so q = Inf, ℓ = 0
        sp = StudentTUniformScoring{Predictive}(2, 5.0; scale_prior = JeffreysPrior(), label_prior = FlatLabelPrior())
        swp = scoring_workspace(sp, n, 1); qp = zeros(n)
        Sp, kp = score_sq_residuals!(swp, qp, sp, p, nothing, [1, 2], n)
        @test qp[5] === Inf
        @test penalties(swp)[5] === 0.0
        @test isfinite(Sp)
        @test !(5 in sweep_order(swp)[1:kp])
    end

    @testset "the predictive scorer reports mahalanobis_distances!'s distances" begin
        n = 8
        cds = [((-1.0)^i * 0.05 * i, gx1, gθ) for i in 1:n]
        p = _CDProblem(cds)
        r = zeros(n); VGC.mahalanobis_distances!(r, p, nothing)
        @test all(>=(0), r)                              # a distance, never the signed residual
        @test r == abs.([VGC.whitened_residual(p, nothing, i) for i in 1:n])
        sp = StudentTUniformScoring{Predictive}(2, 5.0; scale_prior = JeffreysPrior(), label_prior = FlatLabelPrior())
        swp = scoring_workspace(sp, n, 1); qp = zeros(n); rp = zeros(n)
        Σ̃ = VGC.solver_covariance(p, nothing, [1, 2])
        score_sq_residuals!(swp, qp, sp, p, nothing, Σ̃, nothing, n; residuals = rp)
        @test rp == r
    end

    @testset "a rounding-scale hook: the scorer squares sampson_distance" begin
        S2 = SVector{2,Float64}
        F1 = VGC.FundMat{Float64}(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
        F2 = VGC.FundMat{Float64}(0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        cases = (
            (F1, [S2(0.0, 5.0) => S2(0.0, -3.0), S2(1e-18, 5.0) => S2(0.0, -3.0), S2(0.7, 2.0) => S2(-0.4, 1.0)]),
            (F2, [S2(0.0, 0.0) => S2(0.0, 0.0), S2(1e-17, 0.0) => S2(0.0, 1e-17), S2(0.3, -0.2) => S2(0.5, 0.9)]))
        for (F, cs) in cases
            p = _FRProblem(cs)
            n = length(cs)
            d = [VGC.sampson_distance(F, c) for c in cs]
            s = StudentTUniformScoring(2, 5.0; scale_prior = JeffreysPrior(), label_prior = FlatLabelPrior())
            sws = scoring_workspace(s, n, 1); q = zeros(n)
            score_sq_residuals!(sws, q, s, p, F, n)
            @test q == d .^ 2
        end
    end
end
