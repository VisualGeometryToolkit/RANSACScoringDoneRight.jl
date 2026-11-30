# R22: contract test — the scoring contract's sample indices, bounds-checked (`score!` with a `sample`; `test_scoring_contract`)
# The sample-index writes are bounds-checked: an invalid index throws instead of
# writing outside the buffer. Under `@inbounds`, a pool whose `sample_indices`
# held 0 made every Student-t `score!` (hence the marginal `best_pool_model!`)
# write `q[0]`, corrupting the heap into later hangs and crashes far from the
# cause.

@testitem "sample_index_bounds" setup = [PoolFixtures, LineProblems] begin
    using VisualGeometryToolkitCore: StudentTUniformScoring, Predictive, FlatLabelPrior, label_prior, scoring_workspace, score!, score_sq_residuals!, test_scoring_contract, JeffreysPrior, IGPrior   # the Student-t scorer (Core's)
    using Test, StaticArrays
    import VisualGeometryToolkitCore as VGC
    using RANSACScoringDoneRight
    using RANSACScoringDoneRight: precompute_pair
    using VisualGeometryToolkitCore: AbstractConstraintProblem, JeffreysPrior, IGPrior

    # the scalar-constraint problem with a solver covariance (LineProblems)

    @testset "sample indices are bounds-checked" begin
        n = 8
        r = collect(range(0.01, 0.1; length = n))
        s = StudentTUniformScoring(2, 5.0; scale_prior = JeffreysPrior(), label_prior = FlatLabelPrior())
        sws = scoring_workspace(s, n, 1); q = zeros(n)
        @test_throws BoundsError score!(sws, s, q, r, n; sample = [0, 1])
        @test_throws BoundsError score!(sws, s, q, r, n; sample = [1, n + 1])
        S = score!(sws, s, q, r, n; sample = [1, 2])
        test_scoring_contract(s, r; sample = [1, 2])   # a valid sample under the whole contract
        @test isfinite(S) && q[1] == 0.0 && q[2] == 0.0

        sp = StudentTUniformScoring{Predictive}(2, 5.0; codimension = 1, scale_prior = JeffreysPrior(), label_prior = FlatLabelPrior())
        swp = scoring_workspace(sp, n, 1); qp = zeros(n)
        p = ProviderLineProblem(r, false); θ = SVector(0.0, 0.0)
        @test_throws BoundsError score_sq_residuals!(swp, qp, sp, p, θ, [0, 1], n)
        @test isfinite(first(score_sq_residuals!(swp, qp, sp, p, θ, [1, 2], n)))
    end

    @testset "pool staging throws on an invalid sample index too" begin
        # `precompute_pair` silently SKIPPED an out-of-range index until
        # 2026-09-30, where every other scorer threw; the one sample-zeroing
        # loop throws everywhere. "No minimal sample" is a 0-row matrix.
        n, M = 6, 2
        D = rand(Float32, n, M)
        pool(S) = identity_pool(D; sample_indices = S, errors_r = zeros(M), errors_t = zeros(M))
        @test_throws BoundsError precompute_pair(pool(zeros(Int, 2, M)), D)
        @test_throws BoundsError precompute_pair(pool(fill(n + 1, 2, M)), D)
        pp = precompute_pair(pool([1 2; 3 4]), D)
        @test all(pp.sorted_sq[1:2, :] .== 0) && issorted(pp.sorted_sq[:, 1])
        @test precompute_pair(pool(zeros(Int, 0, M)), D).sorted_sq[1, 1] > 0
    end
end
