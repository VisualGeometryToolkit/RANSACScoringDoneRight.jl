# R22: contract test — the scoring workspace's accessors (`resize!`, `consensus_order`, `inlier_count` after `score!`), the Student-t scorer under the scoring contract (`test_scoring_contract`)
# Accessors for the structs downstream code used to read by field name, and
# `resize!(::ScoringWorkspace, n)`, which replaced VisualGeometryToolkitEstimation's
# `_set_n!` reaching into seven workspace fields.

@testitem "accessors" begin
    using VisualGeometryToolkitCore: StudentTUniformScoring, FlatLabelPrior, ProfiledLabelPrior, BetaLabelPrior, label_prior_table, label_prior, ScoringWorkspace, scoring_workspace, default_scoring_workspace, sweep_order, penalties, sort_key, lg_table, score!, inlier_count, JeffreysPrior, IGPrior   # the Student-t scorer (Core's)
    using Test
    using RANSACScoringDoneRight
    using VisualGeometryToolkitCore: IGPrior, outlier_halfwidth, scale_prior, minimal_sample_size, codimension,
        score!, inlier_count, consensus_order, partition_rss, test_scoring_contract

    @testset "accessors" begin
        prior = IGPrior(1.5, 0.25)
        s = StudentTUniformScoring(4, 3.0; scale_prior = prior, codimension = 2, label_prior = FlatLabelPrior())
        @test outlier_halfwidth(s) === s.outlier_model.outlier_halfwidth === 3.0
        @test minimal_sample_size(s) === s.model_dof === 4
        @test scale_prior(s) === s.scale_prior === prior
        @test codimension(s) === 2

        sws = scoring_workspace(s, 20, 2)
        @test sweep_order(sws) === sws.perm
        @test penalties(sws) === sws.penalties
        @test sort_key(sws) === sws.sort_key
        @test lg_table(sws) === sws.lg_table
        @test scale_prior(sws) === prior

        # the scoring contract reads the workspace through its accessors
        n = 12
        r = sqrt.(Float64[0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 9.0, 16.0, 25.0, 36.0])
        s1 = StudentTUniformScoring(4, 10.0; scale_prior = JeffreysPrior(), label_prior = FlatLabelPrior())
        W = scoring_workspace(s1, n, 1)
        score!(W, s1, zeros(n), r, n)
        @test inlier_count(s1, W) === W.k
        @test consensus_order(s1, W) === sweep_order(W)
        test_scoring_contract(s1, r)
    end

    @testset "resize!(::ScoringWorkspace, n) == a fresh workspace for n" begin
        dg, m, halfwidth = 1, 4, 2.0
        r = Float64[0.01, -0.03, 0.02, 0.05, -0.04, 0.06, 0.015, -0.025,
                    1.3, -1.7, 0.9, 1.9, -1.1, 0.7, 0.012, -0.018, 2.2, 0.03]
        for label_prior in (FlatLabelPrior(), ProfiledLabelPrior(), BetaLabelPrior(0.5, 0.5)),
            prior in (IGPrior(), IGPrior(1.5, 0.01))
            s = StudentTUniformScoring(m, halfwidth; scale_prior = prior, label_prior)
            big = scoring_workspace(s, 40, dg)
            for n in (length(r), 9, length(r))            # trim, trim further, regrow
                @test resize!(big, n) === big
                @test length(sweep_order(big)) == length(big.scratch) == n
                @test length(penalties(big)) == length(sort_key(big)) == n
                @test all(iszero, penalties(big))
                @test length(big.radix.keys) == length(big.radix.keys2) ==
                      length(big.radix.perm2) == n
                # the label prior's table is REBUILT for n, not truncated from N = 40
                @test big.prior_table == label_prior_table(n, label_prior)

                fresh = scoring_workspace(s, n, dg)
                got  = (score!(big, s, zeros(n), r[1:n], n), inlier_count(s, big))
                want = (score!(fresh, s, zeros(n), r[1:n], n), inlier_count(s, fresh))
                @test got === want
                @test sweep_order(big) == sweep_order(fresh)
            end
        end
        # the table cannot outgrow its build size: the workspace does not record dg
        sws = default_scoring_workspace(10; scale_prior = JeffreysPrior(), label_prior = FlatLabelPrior())   # both priors stated (Core)
        @test_throws ArgumentError resize!(sws, 11)
        @test_throws ArgumentError resize!(sws, -1)
        # the table follows the workspace's label prior through any size, n = 0 included
        sp = scoring_workspace(StudentTUniformScoring(4, 2.0; label_prior = ProfiledLabelPrior(), scale_prior = JeffreysPrior()), 10, 1)
        resize!(sp, 0)
        @test isempty(sp.prior_table)
        resize!(sp, 7)
        @test sp.prior_table == label_prior_table(7, ProfiledLabelPrior())
    end

    @testset "partition_rss: the swept partition's RSS from plain residuals" begin
        n, m = 14, 4
        r = Float32[0.01, -0.03, 0.02, 0.05, -0.04, 0.06, 0.015, -0.025, 1.3, -1.7, 0.9, 1.9, -1.1, 0.7]
        s = StudentTUniformScoring(m, 2.0; scale_prior = JeffreysPrior(), label_prior = FlatLabelPrior())
        sws = scoring_workspace(s, n, 1)
        _, k = (score!(sws, s, zeros(n), r, n), inlier_count(s, sws))
        @test m < k < n
        # the loop VisualGeometryToolkitEstimation's seed partition hand-rolled, verbatim
        RSS = 0.0
        for j in 1:k
            RSS += Float64(r[sweep_order(sws)[j]])^2
        end
        @test partition_rss(sweep_order(sws), r, k) === RSS
        @test partition_rss(sweep_order(sws), r, k) ≈ sum(abs2, Float64.(r[sweep_order(sws)[1:k]])) rtol = 1e-14
        @test partition_rss(sweep_order(sws), r, 0) === 0.0
    end
end
