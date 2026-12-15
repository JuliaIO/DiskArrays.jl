using DiskArrays
using DiskArrays: ReshapedDiskArray, PermutedDiskArray, DiskIndex
using DiskArrays.TestTypes
using Test
using Statistics
using Aqua
using ConstructionBase
using TraceFuns, Suppressor

include("chunkexists.jl")

# Run with any code changes
# using JET
# JET.report_package(DiskArrays)

include("backend_tests.jl")

@testset "Aqua.jl" begin
    Aqua.test_ambiguities([DiskArrays, Base, Core])
    Aqua.test_unbound_args(DiskArrays)
    Aqua.test_stale_deps(DiskArrays)
    Aqua.test_undefined_exports(DiskArrays)
    Aqua.test_project_extras(DiskArrays)
    Aqua.test_deps_compat(DiskArrays)
end

@testset "allowscalar" begin
    DiskArrays.allowscalar(false)
    @test DiskArrays.canscalar() == false
    @test DiskArrays.checkscalar(Bool, fill(Int), ()) == true # Always allowed for zero dimensional
    @test DiskArrays.checkscalar(Bool, zeros(5, 5, 5), (1, 2, 3)) == false
    @test DiskArrays.checkscalar(Bool, zeros(5, 5, 5), (1, 2:5, :)) == true
    DiskArrays.allowscalar(true)
    @test DiskArrays.canscalar() == true
    @test DiskArrays.checkscalar(Bool, fill(Int), ()) == true
    @test DiskArrays.checkscalar(Bool, zeros(5, 5, 5), (1, 2, 3)) == true
    @test DiskArrays.checkscalar(Bool, zeros(5, 5, 5), (:, 2:5, 3)) == true
    a = AccessCountDiskArray(reshape(1:24, 2, 3, 4), chunksize=(2, 2, 2))
    @test a[1, 2, 3] == 15
    @test a[1, 2, 3, 1] == 15
    @test_throws BoundsError a[1, 2]
    @test a[CartesianIndex(1, 2), 3] == 15
    @test a[CartesianIndex(1, 2, 3)] == 15
end

@testset "isdisk" begin
    a = reshape(1:24, 2, 3, 4)
    da = AccessCountDiskArray(a; chunksize=(2, 2, 2))
    @test DiskArrays.isdisk(da)
    @test !DiskArrays.isdisk(a)
end

@testset "getindex with empty array" begin
    a = AccessCountDiskArray(reshape(1:24, 2, 3, 4), chunksize=(2, 2, 2))
    @test a[Int[]] == Float64[]
end

function test_getindex(a)
    @test a[2, 3, 1] == 10
    @test a[CartesianIndex(2, 3), 1] == 10
    @test a[2, CartesianIndex(3,), 1] == 10
    @test a[CartesianIndex(2, 3, 1)] == 10
    @test a[1:2, CartesianIndex(3, 1, 1)] == 9:10
    @test a[2, 3] == 10
    @test a[CartesianIndex(2, 3)] == 10
    @test a[2, 3, 1, 1] == 10
    @test a[:, 1] == [1, 2, 3, 4]
    @test a[1:2, 1:2, 1, 1] == [1 5; 2 6]
    @test a[end:-1:1, 1, 1] == [4, 3, 2, 1]
    @test a[2, 3, 1, 1:1] == [10]
    @test a[2, 3, 1, [1], [1]] == fill(10, 1, 1)
    @test a[:, 3, 1, [1]] == reshape(9:12, 4, 1)
    @test a[:, CartesianIndex(3, 1), [1]] == reshape(9:12, 4, 1)
    @test a[CartesianIndices((1:2, 1:2)), 1] == [1 5; 2 6]
    @test getindex_count(a) == 16
    # Test bitmask indexing
    m = falses(4, 5, 1)
    m[2, [1, 2, 3, 5], 1] .= true
    @test a[m] == [2, 6, 10, 18]
    # Test linear indexing
    @test a[:] == 1:20
    @test a[11:15] == 11:15
    @test a[20:-1:9] == 20:-1:9
    @test a[[3, 5, 8]] == [3, 5, 8]
    @test a[2:4:14] == [2, 6, 10, 14]
    # Test that readblock was called exactly onces for every getindex
    @test a[2:2:4, 1:2:5] == [2 10 18; 4 12 20]
    @test a[2:2:4, 1:2:5] == [2 10 18; 4 12 20]
    @test a[[1, 3, 4], [1, 3], 1] == [1 9; 3 11; 4 12]
    @testset "boundscheck" begin
        # size(a) (4,5,1)
        @test_throws BoundsError a[6, 1, 1]
        @test_throws BoundsError a[1, :, 99]
        @test_throws BoundsError a[1, 1:2:99, 1]
        @test_throws BoundsError a[CartesianIndex(2, 99), 1]
        @test_throws BoundsError a[[1, 99], [1, 2], 1] 
    end
    @testset "allowscalar" begin
        DiskArrays.allowscalar(false)
        @test_throws ErrorException a[2, 3, 1]
        @test_throws ErrorException a[5]
        DiskArrays.allowscalar(true)
        @test a[2, 3, 1] == 10
        @test a[5] == 5
    end
end

function test_setindex(a)
    a[CartesianIndex(1, 1), 1] = 1
    a[1, 2] = 2
    a[1, 3, 1, 1] = 3
    a[2:2, :] = [1, 2, 3, 4, 5]
    a[3, 3:4, 1, 1] = [3, 4]
    # Test bitmask indexing
    m = falses(4, 5, 1)
    m[4, :, 1] .= true
    a[m] = [10, 11, 12, 13, 14]
    # Test that readblock was called exactly onces for every getindex
    @test setindex_count(a) == 6
    @test trueparent(a)[1, 1:3, 1] == [1, 2, 3]
    @test trueparent(a)[2, :, 1] == [1, 2, 3, 4, 5]
    @test trueparent(a)[3, 3:4, 1] == [3, 4]
    @test trueparent(a)[4, :, 1] == [10, 11, 12, 13, 14]
    a[1:2:4, 1:2:5, 1] = [1 2 3; 5 6 7]
    @test trueparent(a)[1:2:4, 1:2:5, 1] == [1 2 3; 5 6 7]
    @test setindex_count(a) == 7
    a[[2, 4], 1:2, 1] = [1 2; 5 6]
    @test trueparent(a)[[2, 4], 1:2, 1] == [1 2; 5 6]
    @test setindex_count(a) == 8
    a[CartesianIndex(1, 1, 1)] = -10
    @test trueparent(a)[1, 1, 1] == -10
    # Repeated indices do not cover their span, so the block has to be read
    # before it is written back, and the last assignment wins:
    a[1:3, 1, 1] = [101, 102, 103]
    reads = getindex_count(a)
    a[[1, 1, 3], 1, 1] = [1, 2, 3]
    @test trueparent(a)[1:3, 1, 1] == [2, 102, 3]
    @test getindex_count(a) > reads
    # Repeated indices that still select every element in their span need no read:
    reads = getindex_count(a)
    a[[1, 2, 1], 1, 1] = [1, 2, 3]
    @test trueparent(a)[1:2, 1, 1] == [3, 2]
    @test getindex_count(a) == reads
    # A mask that selects every element in its span needs no read either:
    m = falses(4, 5, 1)
    m[1:3, 1:2, 1] .= true
    a[m] = 11:16
    @test trueparent(a)[1:3, 1:2, 1] == reshape(11:16, 3, 2)
    @test getindex_count(a) == reads
end

function test_view(a)
    v = view(a, 2:3, 2:4, 1)

    @test @inferred(size(v)) == (2, 3)
    v[1:2, 1] = [1, 2]
    v[1:2, 2:3] = [4 4; 4 4]
    @test v[1:2, 1] == [1, 2]
    @test v[1:2, CartesianIndex(1,)] == [1, 2]
    @test v[1:2, CartesianIndex(1, 1)] == [1, 2]
    @test v[1:2, 2:3] == [4 4; 4 4]
    @test trueparent(a)[2:3, 2] == [1, 2]
    @test trueparent(a)[2:3, 3:4] == [4 4; 4 4]
    @test getindex_count(a) == 4
    @test setindex_count(a) == 2

    v2 = view(a, 2:3, 2:4, Int[])
    @test size(eachchunk(v2)) == (1, 1, 0)
end

function test_reductions(af)
    data = rand(10, 20, 2)
    for f in (
        minimum,
        maximum,
        prod,
        sum,
        (i, args...; kwargs...) -> all(j -> j > 0.1, i, args...; kwargs...),
        (i, args...; kwargs...) -> any(j -> j < 0.1, i, args...; kwargs...),
        (i, args...; kwargs...) -> count(j -> j < 0.1, i, args...; kwargs...),
        (i, args...; kwargs...) -> mapreduce(x -> 2 * x, +, i, args...; kwargs...),
    )
        a = af(data)
        @test isapprox(f(a), f(data))
        @test getindex_count(a) <= 10
        # And test reduction along dimensions
        a = AccessCountDiskArray(data; chunksize=(5, 4, 2))
        @test all(isapprox.(f(a; dims=2), f(data; dims=2)))
        # The minimum and maximum functions do some initialization, which will increase
        # the number of reads
        @test f in (minimum, maximum) || getindex_count(a) <= 12
        a = AccessCountDiskArray(data; chunksize=(5, 4, 2))
        @test all(isapprox.(f(a; dims=(1, 3)), f(data; dims=(1, 3))))
        @test f in (minimum, maximum) || getindex_count(a) <= 12
    end
end

function test_broadcast(a_disk1)
    a_disk2 = AccessCountDiskArray(rand(1:10, 1, 9); chunksize=(1, 3))
    a_mem = reshape(1:2, 1, 1, 2)

    s = a_disk1 .+ a_disk2 .* Ref(2) ./ (2,)
    # Test lazy broadcasting
    @test s isa DiskArrays.BroadcastDiskArray
    @test s === DiskArrays.BroadcastDiskArray(s.broadcasted)
    @test getindex_count(a_disk1) == 0
    @test setindex_count(a_disk1) == 0
    @test getindex_count(a_disk2) == 0
    @test setindex_count(a_disk2) == 0
    @test size(s) == (10, 9, 2)
    @test eltype(s) == Float64
    # Lets merge another broadcast
    s2 = s ./ a_mem
    @test s isa DiskArrays.BroadcastDiskArray
    @test getindex_count(a_disk1) == 0
    @test getindex_count(a_disk2) == 0
    @test size(s) == (10, 9, 2)
    @test eltype(s) == Float64
    # And now do the computation with Array as a sink
    aout = zeros(10, 9, 2)
    aout .= s2 .* 2 ./ Ref(2)
    # Test if the result is correct
    @test aout == (trueparent(a_disk1) .+ trueparent(a_disk2)) ./ a_mem
    @test getindex_count(a_disk1) == 6
    @test getindex_count(a_disk2) == 6
    # Now use another DiskArray as the output
    aout = AccessCountDiskArray(zeros(10, 9, 2); chunksize=(5, 3, 2))
    aout .= s ./ a_mem
    @test trueparent(aout) == (trueparent(a_disk1) .+ trueparent(a_disk2)) ./ a_mem
    @test setindex_count(aout) == 6
    @test getindex_count(a_disk1) == 12
    @test getindex_count(a_disk2) == 12
    # Test reduction of broadcasted expression
    r = sum(s2; dims=(1, 2))
    @test all(
        isapprox.(
            sum((trueparent(a_disk1) .+ trueparent(a_disk2)) ./ a_mem; dims=(1, 2)), r
        ),
    )
    @test getindex_count(a_disk1) == 18
    @test getindex_count(a_disk2) == 18
end

@testset "GridChunks object" begin
    using DiskArrays: GridChunks, RegularChunks, IrregularChunks, subsetchunks
    a1 = RegularChunks(5, 2, 10)
    @test_throws BoundsError a1[0]
    @test_throws BoundsError a1[4]
    @test a1[1] == 1:3
    @test a1[2] == 4:8
    @test a1[3] == 9:10
    @test length(a1) == 3
    @test size(a1) == (3,)
    @test size(a1, 2) == 1
    @test subsetchunks(a1, 1:10) === a1
    @test subsetchunks(a1, 4:9) === RegularChunks(5, 0, 6)
    @test subsetchunks(a1, Int[]) === RegularChunks(1, 0, 0)
    @test subsetchunks(a1, 5:4) === RegularChunks(1, 0, 0)
    @test subsetchunks(a1, 2:2:8) === RegularChunks(3, 2, 4)
    @test subsetchunks(a1, 10:-2:1) === RegularChunks(3, 2, 5)
    a2 = RegularChunks(2, 0, 20)
    @test a2[1] == 1:2
    @test a2[2] == 3:4
    @test a2[10] == 19:20
    @test length(a2) == 10
    @test size(a2) == (10,)
    @test_throws BoundsError a2[0]
    @test_throws BoundsError a2[11]
    @test_throws ArgumentError RegularChunks(0, 2, 10)
    @test_throws ArgumentError RegularChunks(2, -1, 10)
    @test_throws ArgumentError RegularChunks(2, 2, 10)
    @test_throws ArgumentError RegularChunks(5, 2, -1)
    b1 = IrregularChunks(; chunksizes=[3, 3, 4, 3, 3])
    @test b1[1] == 1:3
    @test b1[2] == 4:6
    @test b1[3] == 7:10
    @test b1[4] == 11:13
    @test b1[5] == 14:16
    @test length(b1) == 5
    @test size(b1) == (5,)
    @test_throws BoundsError b1[0]
    @test_throws BoundsError b1[6]
    @test subsetchunks(b1, 1:15) == IrregularChunks(; chunksizes=[3, 3, 4, 3, 2])
    @test subsetchunks(b1, 3:10) == IrregularChunks(; chunksizes=[1, 3, 4])
    @test subsetchunks(b1, Int[]) == IrregularChunks(; chunksizes=Int[])
    @test subsetchunks(b1, 5:4) == IrregularChunks(; chunksizes=Int[])
    @test subsetchunks(b1, 2:2:15) == IrregularChunks(; chunksizes=[1, 2, 2, 1, 1])
    @test subsetchunks(b1, 14:-2:1) == IrregularChunks(; chunksizes=[1, 1, 2, 2, 1])
    gridc = GridChunks(a1, a2, b1)
    @test eltype(gridc) <: Tuple{UnitRange,UnitRange,UnitRange}
    @test gridc[1, 1, 1] == (1:3, 1:2, 1:3)
    @test gridc[2, 2, 2] == (4:8, 3:4, 4:6)
    @test_throws BoundsError gridc[4, 1, 1]
    @test size(gridc) == (3, 10, 5)
    @test DiskArrays.approx_chunksize(gridc) == (5, 2, 3)
    @test DiskArrays.grid_offset(gridc) == (2, 0, 0)
    @test DiskArrays.max_chunksize(gridc) == (5, 2, 4)
    @test_throws ArgumentError IrregularChunks([1, 2, 3])
    @test_throws ArgumentError IrregularChunks([0, 5, 4])
    # Make sure mixed Integer types work
    @test RegularChunks(Int32(5), 2, UInt32(10)) == RegularChunks(5, 2, 10)
end

@testset "SubsetChunks" begin
    r1 = RegularChunks(10, 2, 30)
    @test subsetchunks(r1, 1:30) == RegularChunks(10, 2, 30)
    @test subsetchunks(r1, 30:-1:1) == RegularChunks(10, 8, 30)
    @test subsetchunks(r1, 5:25) == RegularChunks(10, 6, 21)
    @test subsetchunks(r1, 25:-1:5) == RegularChunks(10, 3, 21)
    @test subsetchunks(r1, 1:2:30) == RegularChunks(5, 1, 15)
    @test subsetchunks(r1, 30:-2:1) == RegularChunks(5, 4, 15)
    @test subsetchunks(r1, 5:2:25) == RegularChunks(5, 3, 11)
    @test subsetchunks(r1, 25:-2:5) == RegularChunks(5, 1, 11)
    @test subsetchunks(r1, 5:15) == RegularChunks(7, 3, 11)
    @test subsetchunks(r1, 2:10) == RegularChunks(7, 0, 9)
    @test subsetchunks(r1, 15:-1:5) == RegularChunks(7, 0, 11)
    @test subsetchunks(r1, 10:-1:2) == RegularChunks(7, 5, 9)
    @test subsetchunks(r1, 9:14) == RegularChunks(6, 0, 6)
    @test subsetchunks(r1, 9:2:14) == RegularChunks(3, 0, 3)
    @test subsetchunks(r1, 14:-1:9) == RegularChunks(6, 0, 6)
    @test subsetchunks(r1, 14:-2:9) == RegularChunks(3, 0, 3)
    @test subsetchunks(r1, 1:3:30) == IrregularChunks(; chunksizes=[3, 3, 4])
    @test subsetchunks(r1, 28:-3:1) == IrregularChunks(; chunksizes=[4, 3, 3])
    @test subsetchunks(r1, [5, 6, 7, 19, 20, 21]) == [1:3, 4:6]
    @test subsetchunks(r1, [28, 27, 19, 17, 10, 7]) == [1:3, 4:5, 6:6]
    @test subsetchunks(r1, [1, 2, 3]) == [1:3]
    @test subsetchunks(r1, [1, 2, 3, 10, 11]) == [1:3, 4:5]
    @test subsetchunks(r1, [3, 4, 11, 13, 1]) == [1:2, 3:4, 5:5]

    r2 = IrregularChunks(; chunksizes=[3, 3, 4, 3, 3, 4])
    @test subsetchunks(r2, 1:20) == r2
    @test subsetchunks(r2, 3:18) == IrregularChunks(; chunksizes=[1, 3, 4, 3, 3, 2])
    @test subsetchunks(r2, 5:10) == [1:2, 3:6]
    @test subsetchunks(r2, 4:8) == [1:3, 4:5]
    @test subsetchunks(r2, [2:9; 11:18]) == RegularChunks(3, 1, 16)
end

@testset "ChunkedDiskArray" begin
    a = ChunkedDiskArray(reshape(1:1000, (10, 20, 5)); chunksize=(2, 5, 1))
    v = view(a, 1:2, 1, 1:3)
    @test v == [1 201 401; 2 202 402]
    @test DiskArrays.haschunks(a) == DiskArrays.Chunked()
    @test size(DiskArrays.eachchunk(a)) == (5, 4, 5)
end

@testset "UnchunkedDiskArray" begin
    a = UnchunkedDiskArray(reshape(1:1000, (10, 20, 5)))
    v = view(a, 1:2, 1, 1:3)
    @test v == [1 201 401; 2 202 402]
    @test DiskArrays.haschunks(a) == DiskArrays.Unchunked()
    @test size(DiskArrays.eachchunk(a)) == (1, 1, 1)
    @test Array(view(a, :, 1:0, :)) == zeros(Int, 10, 0, 5)
    @test convert(Vector, UnchunkedDiskArray(zeros(0))) == Float64[]
    # a broadcast is chunked by the size of its elements, not read in one piece
    @test length(DiskArrays.eachchunk(UnchunkedDiskArray(1:10^8) .+ 1)) > 1
end

@testset "Index strategy decisions" begin
    @test DiskArrays.has_chunk_gap(10, [1, 8]) == false
    @test DiskArrays.has_chunk_gap(10, [1, 8, 30]) == true
    @test DiskArrays.is_sparse_index([1:10; 40:50]; density_threshold=0.5) == true
    @test DiskArrays.is_sparse_index([1:10; 40:50]; density_threshold=0.1) == false
    @test DiskArrays.numdistinct([1, 1, 3]) == 2
    @test DiskArrays.numdistinct([1, 2, 3]) == 3
    @test DiskArrays.numdistinct(1:2:5) == 3
    @test DiskArrays.numdistinct(trues(2, 2)) == 4
    @test DiskArrays.numdistinct(CartesianIndex.([(1, 1), (1, 1), (2, 2)])) == 2
    @test DiskArrays.numdistinct(DiskArrays.RangeIndex(1:3)) == 3
    @test DiskArrays.needs_read_before_write([1, 1, 3])
    @test !DiskArrays.needs_read_before_write([1, 2, 1])
    @test !DiskArrays.needs_read_before_write(1:3)
    @test DiskArrays.needs_read_before_write(1:2:5)
    @test !DiskArrays.needs_read_before_write(1)
    @test !DiskArrays.needs_read_before_write(:)
    @test !DiskArrays.needs_read_before_write(DiskArrays.RangeIndex(1:3))
end

@testset "AbstractDiskArray getindex" begin
    for bs in (DiskArrays.ChunkRead, DiskArrays.SubRanges)
        for sr in (DiskArrays.CanStepRange(), DiskArrays.NoStepRange())
            for ds in (0.5, 1.0)
                a = AccessCountDiskArray(reshape(1:20, 4, 5, 1), batchstrategy=bs(sr, ds))
                test_getindex(a)
            end
        end
    end
end

@testset "AbstractDiskArray setindex" begin
    for BS in (DiskArrays.ChunkRead, DiskArrays.SubRanges)
        for sr in (DiskArrays.CanStepRange(), DiskArrays.NoStepRange())
            a = AccessCountDiskArray(zeros(Int, 4, 5, 1), batchstrategy=BS(sr, 0.5))
            test_setindex(a)
        end
    end
    # Repeated indices in a write that is split into batches:
    for batchstrategy in (DiskArrays.ChunkRead(), DiskArrays.SubRanges())
        b = AccessCountDiskArray(fill(102, 16); chunksize=(4,), batchstrategy)
        b[CartesianIndex.([1, 1, 3, 16])] = 1:4
        @test trueparent(b) == [2; 102; 3; fill(102, 12); 4]
        @test getindex_log(b) == [(1:3,)]
    end
    # Nothing is read for an empty write, whatever the other indices span:
    e = AccessCountDiskArray(zeros(Int, 4, 0); chunksize=(2, 1))
    e[[1, 4], Int[]] = zeros(Int, 2, 0)
    @test getindex_count(e) == 0
end

@testset "Zerodimensional" begin
    a = AccessCountDiskArray(zeros(Int))
    @test a[] == 0
    @test a[1] == 0
    a[] = 5
    @test a[] == 5
    a[1] = 6
    @test a[] == 6
end

# https://github.com/JuliaIO/DiskArrays.jl/issues/290
# A backend can return an iterator of rectangles instead of a GridChunks.
struct VecIteratorChunks{T,N,A<:AbstractArray{T,N}} <: AbstractDiskArray{T,N}
    store::A
end
Base.size(a::VecIteratorChunks) = size(a.store)
function DiskArrays.eachchunk(a::VecIteratorChunks)
    return (CartesianIndices(c) for c in eachchunk(a.store))
end
function DiskArrays.readblock!(a::VecIteratorChunks, out, r::AbstractUnitRange...)
    return DiskArrays.readblock!(a.store, out, r...)
end
function DiskArrays.writeblock!(a::VecIteratorChunks, src, r::AbstractUnitRange...)
    return DiskArrays.writeblock!(a.store, src, r...)
end

@testset "vec of a disk array" begin
    values = reshape(collect(1:40), 10, 2, 2)
    a = AccessCountDiskArray(copy(values); chunksize=(3, 1, 1))
    v = vec(a)
    @test size(v) == (40,)
    DiskArrays.readblock!(v, Int[], 2:1)
    DiskArrays.writeblock!(v, Int[], 2:1)
    @test getindex_count(a) == 0
    @test setindex_count(a) == 0
    @test v[9:12] == 9:12
    @test sum(r -> prod(length, r), getindex_log(a)) == 4
    @test v[:] == vec(values)

    view(v, 9:12) .= -1
    vec(values)[9:12] .= -1
    @test parent(a) == values
    @test view(v, 9:12, 1)[:] == vec(values)[9:12]
    @test_throws BoundsError view(v, 9:12, 2)
    parent(a)[1, 1, 2] = 71
    @test v[21:21] == [71]
    @test vec(view(a, :, 1, :))[:] == vec(view(parent(a), :, 1, :))
    @test isempty(vec(ChunkedDiskArray(zeros(Int, 0, 2); chunksize=(1, 1)))[:])
    @test vec(ChunkedDiskArray(fill(8)))[:] == [8]

    vi = vec(VecIteratorChunks(a))
    reference = vec(copy(parent(a)))
    @test vi[9:12] == reference[9:12]
    vi[9:8:33] = view(vi, 1:8:25)
    reference[9:8:33] = reference[1:8:25]
    @test vi[:] == reference
    DiskArrays.writeblock!(vi, view(vi, length(vi):-1:1), 1:length(vi))
    @test vec(parent(a)) == reverse(reference)
end

# https://github.com/JuliaIO/DiskArrays.jl/issues/285
@testset "basic array ops work for 0-dimensional arrays" begin
    @testset "Int" begin
        aval, bval = 2, 3
        a = UnchunkedDiskArray(fill(aval))
        b = UnchunkedDiskArray(fill(bval))
        @testset for op in (-, +)
            cval = op(aval, bval)
            c = @inferred op(a, b)
            @test c isa Array{typeof(cval),0}
            @test c[] == cval
        end
    end
    @testset "Bool" begin
        a = UnchunkedDiskArray(fill(true))
        cval = true * false
        c = @inferred a * false
        @test c isa BitArray{0}
        @test c[] == cval
    end
end

# https://github.com/JuliaIO/DiskArrays.jl/issues/289
@testset "iteration works for 0-dimensional arrays" begin
    a = UnchunkedDiskArray(fill(42))
    @test iterate(a) == (42, 2)
    @test iterate(a, 1) == (42, 2)
    @test iterate(a, 2) === nothing
    @test collect(a) == fill(42)
end

@testset "Views" begin
    a = AccessCountDiskArray(zeros(Int, 4, 5, 1))
    test_view(a)
end

import Statistics: mean
@testset "Reductions" begin
    a = data -> AccessCountDiskArray(data; chunksize=(5, 4, 2))
    test_reductions(a)

    @testset "Early stopping for all and any" begin
        a = trues(10)
        b = falses(10)
        da = AccessCountDiskArray(a, chunksize=(2,))
        db = AccessCountDiskArray(b, chunksize=(2,))
        @test any(da)
        @test any(==(true), da)
        @test !all(db)
        @test !all(==(true), db)
        @test getindex_count(da) == 2
        @test getindex_count(db) == 2
    end
end

@testset "Reductions of empty arrays" begin
    @testset "size $(size(data))" for data in (Float32[], zeros(Float32, 3, 0), zeros(Float32, 0, 3))
        N = ndims(data)
        for a in (
            UnchunkedDiskArray(data),
            AccessCountDiskArray(data; chunksize=ntuple(_ -> 1, N)),
            AccessCountDiskArray(data; chunksize=ntuple(_ -> 2, N)),
        )
            @test sum(a) === sum(data)
            @test sum(abs, a) === sum(abs, data)
            @test prod(a) === prod(data)
            @test all(>(0), a) === all(>(0), data)
            @test any(>(0), a) === any(>(0), data)
            @test count(>(0), a) === count(>(0), data)
            @test unique(a) == unique(data)
            @test maximum(abs, a) === maximum(abs, data)
            # As for an empty `Array`, there is no neutral element to return:
            @test_throws "reducing over an empty collection" maximum(a)
            @test_throws "reducing over an empty collection" minimum(a)
            a isa AccessCountDiskArray && @test getindex_count(a) == 0
        end
    end
end

@testset "Broadcast" begin
    for batchstrategy in (DiskArrays.ChunkRead(), DiskArrays.SubRanges())
        a_disk1 = AccessCountDiskArray(rand(10, 9, 2); chunksize=(5, 3, 2), batchstrategy)
        test_broadcast(a_disk1)
    end
end

@testset "zip" begin
    a = rand(10, 9, 2)
    b = rand(10, 9, 2)
    da = AccessCountDiskArray(a; chunksize=(5, 3, 2))
    db = AccessCountDiskArray(b; chunksize=(2, 3, 1))
    z = zip(a, b)
    zd = zip(da, db)
    zdc = collect(zd)
    zc = collect(z)
    @test getindex_count(da) == 6
    @test getindex_count(db) == 6
    @test all(zd .== z)
    @test all(zdc .== zc)
    @test zip(a, da, a) isa DiskArrays.DiskZip
    @test zip(da, da, a) isa DiskArrays.DiskZip
    @test zip(da, da, da) isa DiskArrays.DiskZip
    @test zip(a, da, da) isa DiskArrays.DiskZip
    # Should we add moree dispatch to fix this?
    @test_broken zip(a, a, da) isa DiskArrays.DiskZip
    zd3_a = zip(a, da, a)
    zd3_b = zip(da, da, a)
    zd3_c = zip(da, a, a)
    za3 = zip(a, a, a)
    @test collect(zd3_a) == collect(zd3_b) == collect(zd3_c) == collect(za3)
    @test all(zd3_a .== zd3_b .== zd3_c .== za3)
    @test_throws DimensionMismatch zip(da, rand(2, 3, 1))
    # Zipping with a non-array iterator falls back to `Base.zip`
    @test zip(da, Iterators.repeated(1)) isa Iterators.Zip
end

@testset "cat" begin
    da = AccessCountDiskArray(collect(reshape(1:24, 4, 6, 1)))
    a = view(da, :, 1:3, :)
    b = view(da, :, 4:6, :)
    ca = cat(a, b; dims=2)
    @test ca == da
    @test ca .* 2 == da .* 2

    @testset "cat on all dims" begin
        @test collect(cat(a, b; dims=1)) == cat(collect(a), collect(b); dims=1)
        @test collect(cat(a, b; dims=2)) == cat(collect(a), collect(b); dims=2)
        @test collect(cat(a, b; dims=3)) == cat(collect(a), collect(b); dims=3)
        @test collect(cat(a, b; dims=4)) == cat(collect(a), collect(b); dims=4)
        @test collect(cat(a, b; dims=5)) == cat(collect(a), collect(b); dims=5)
    end

    @testset "cat mixed arrays and disk arrays is still a ConcatDiskArray" begin
        @test cat(a, collect(b); dims=1) isa DiskArrays.ConcatDiskArray
        @test collect(cat(a, collect(b); dims=1)) == cat(collect(a), collect(b); dims=1)
        @test cat(collect(a), b; dims=1) isa DiskArrays.ConcatDiskArray
        @test collect(cat(collect(a), b; dims=1)) == cat(collect(a), collect(b); dims=1)
    end

    @testset "cat with 1-Tuple dimension" begin
        @test cat(a, b; dims=(1,)) isa DiskArrays.ConcatDiskArray
        @test cat(a, b; dims=(1,)) == cat(a, b; dims=1)
        @test collect(cat(a, b; dims=(1,))) == cat(collect(a), collect(b); dims=(1,))
        @test collect(cat(a, b; dims=(2,))) == cat(collect(a), collect(b); dims=(2,))
        @test collect(cat(a, b; dims=(3,))) == cat(collect(a), collect(b); dims=(3,))
        @test collect(cat(a, b; dims=(4,))) == cat(collect(a), collect(b); dims=(4,))
        @test collect(cat(a, b; dims=(5,))) == cat(collect(a), collect(b); dims=(5,))
    end

    @testset "cat with 2-tuple" begin
        @test_throws ArgumentError cat(a, b, dims=(1, 2))
    end

    @testset "write concat" begin
        ca .= reshape(0:23, 4, 6)
        @test sum(ca) == sum(0:23)
    end

    @testset "Concatenation of unchunked arrays" begin
        a = UnchunkedDiskArray(rand(10, 20))
        b = UnchunkedDiskArray(rand(15, 20))
        c = UnchunkedDiskArray(rand(18, 20))
        d = cat(a, b, c; dims=1)
        @test DiskArrays.eachchunk(d) == [(1:10, 1:20); (11:25, 1:20); (26:43, 1:20);;]
        @test DiskArrays.haschunks(d) isa DiskArrays.Chunked
    end

    @testset "cat mixed chunk size" begin
        a = AccessCountDiskArray(collect(1:10); chunksize=(3,))
        b = AccessCountDiskArray(collect(1:9); chunksize=(4,))
        c = AccessCountDiskArray(collect(1:7); chunksize=(3,))
        d = cat(a, b, c; dims=1)
        @test d == [1:10; 1:9; 1:7]
        @test DiskArrays.eachchunk(d) == [
            (1:3,)
            (4:6,)
            (7:9,)
            (10:10,)
            (11:14,)
            (15:18,)
            (19:19,)
            (20:22,)
            (23:25,)
            (26:26,)
        ]
        d .= 1:26
        @test d == 1:26
        @test c == 20:26
        # arrays whose chunk grid has an offset keep their chunks:
        t1 = DiskArrays.mockchunks(collect(1:7), GridChunks(RegularChunks(4, 1, 7)))
        t2 = DiskArrays.mockchunks(collect(8:14), GridChunks(RegularChunks(4, 1, 7)))
        @test vcat(t1, t2) == 1:14
        @test collect(eachchunk(vcat(t1, t2)).chunks[1]) == [1:3, 4:7, 8:10, 11:14]
    end

    @testset "cat with zero-length parts" begin
        a = AccessCountDiskArray(collect(1:2); chunksize=(2,))
        e = AccessCountDiskArray(Int[]; chunksize=(2,))
        @test cat(e, a, e, a; dims=1) == [1, 2, 1, 2]
        n = AccessCountDiskArray(collect(1:10); chunksize=(4,))
        @test vcat(e, e) == Int[]
        @test vcat(e, n) == vcat(n, e) == 1:10
        @test eachchunk(vcat(e, n)) == eachchunk(vcat(n, e)) == eachchunk(n)
        ei = DiskArrays.mockchunks(Int[], GridChunks(IrregularChunks(; chunksizes=Int[])))
        @test vcat(ei, n) == vcat(n, ei) == 1:10
        @test eachchunk(vcat(ei, n)) == eachchunk(vcat(n, ei)) == eachchunk(n)
        m0 = ChunkedDiskArray(zeros(Int, 2, 0); chunksize=(2, 1))
        m = ChunkedDiskArray(collect(reshape(1:6, 2, 3)); chunksize=(2, 2))
        @test hcat(m0, m0) == zeros(Int, 2, 0)
        @test hcat(m0, m) == hcat(m, m0) == m
        @test cat(m, m0, m; dims=2) == repeat(collect(m), 1, 2)
        c = vcat(n, e, a)
        c[:] = 12:-1:1
        @test c[:] == 12:-1:1
        @test getindex_count(e) == setindex_count(e) == 0
    end

    @testset "ConcatDiskArray works for mixed element types" begin
        da1 = AccessCountDiskArray(collect(Float64, reshape(1:24, 4, 6, 1)))
        da2 = AccessCountDiskArray(collect(Float32, reshape(1:24, 4, 6, 1)))
        @test eltype(da1) <: Float64
        @test eltype(da2) <: Float32
        c = DiskArrays.ConcatDiskArray([da1, da2])

        @test eltype(c) <: Float64
        slic = c[:, 1, 1]
        @test slic isa Vector{Float64}
        @test slic == Float64[1, 2, 3, 4, 1, 2, 3, 4]
    end

    @testset "Concat DiskArray with fill zero tiles" begin
        a = zeros(Int, 3, 4)
        b = ones(Int, 2, 4)
        c = fill(2, 3, 5)
        d = fill(0, 2, 5)
        aconc = DiskArrays.ConcatDiskArray(reshape([a, b, c, DiskArrays.MissingTile(0)], 2, 2))
        abase = [a c; b d]
        @test all(isequal.(aconc[:, :], abase))
        @test all(isequal.(aconc[3:4, 4:6], abase[3:4, 4:6]))
        ch = DiskArrays.eachchunk(aconc)
        @test ch.chunks[1] == [1:3, 4:5]
        @test ch.chunks[2] == [1:4, 5:9]
        @test eltype(aconc) == Int

        a = ones(100, 50)
        b = [rem(i.I[3], 5) == 0 ? DiskArrays.MissingTile(0) : a for i in CartesianIndices((1, 1, 100))]
        b[1] = DiskArrays.MissingTile(0)
        a_conc = DiskArrays.ConcatDiskArray(b)
        ch = eachchunk(a_conc)
        @test ch.chunks[1] == [1:100]
        @test ch.chunks[2] == [1:50]
        @test ch.chunks[3] === DiskArrays.RegularChunks(1, 0, 100)

        @test all(isequal.(a_conc[2, 2, 1:5], [0, 1.0, 1.0, 1.0, 0]))
        @test all(isequal.(a_conc[end, end, 95:100], [0, 1.0, 1.0, 1.0, 1.0, 0]))

    end


    @testset "Concat DiskArray with missing tiles" begin
        a = zeros(Int, 3, 4)
        b = ones(Int, 2, 4)
        c = fill(2, 3, 5)
        d = fill(missing, 2, 5)
        aconc = DiskArrays.ConcatDiskArray(reshape([a, b, c, DiskArrays.MissingTile(missing)], 2, 2))
        abase = [a c; b d]
        @test all(isequal.(aconc[:, :], abase))
        @test all(isequal.(aconc[3:4, 4:6], abase[3:4, 4:6]))
        ch = DiskArrays.eachchunk(aconc)
        @test ch.chunks[1] == [1:3, 4:5]
        @test ch.chunks[2] == [1:4, 5:9]
        @test eltype(aconc) == Union{Int, Missing}

        a = ones(100, 50)
        b = [rem(i.I[3], 5) == 0 ? DiskArrays.MissingTile(missing) : a for i in CartesianIndices((1, 1, 100))]
        b[1] = DiskArrays.MissingTile(missing)
        a_conc = DiskArrays.ConcatDiskArray(b)
        ch = eachchunk(a_conc)
        @test ch.chunks[1] == [1:100]
        @test ch.chunks[2] == [1:50]
        @test ch.chunks[3] === DiskArrays.RegularChunks(1, 0, 100)

        @test all(isequal.(a_conc[2, 2, 1:5], [missing, 1.0, 1.0, 1.0, missing]))
        @test all(isequal.(a_conc[end, end, 95:100], [missing, 1.0, 1.0, 1.0, 1.0, missing]))

    end

    @testset "Concat DiskArray with fill zero vector tiles" begin
        a = fill([1,1], 3, 4)
        b = fill([1,2], 2, 4)
        c = fill([2,1], 3, 5)
        d = fill([2,2], 2, 5)
        aconc = DiskArrays.ConcatDiskArray(reshape([a, b, c, DiskArrays.MissingTile([2,2])], 2, 2))
        abase = [a c; b d]
        @test all(isequal.(aconc[:, :], abase))
        @test all(isequal.(aconc[3:4, 4:6], abase[3:4, 4:6]))
        ch = DiskArrays.eachchunk(aconc)
        @test ch.chunks[1] == [1:3, 4:5]
        @test ch.chunks[2] == [1:4, 5:9]
        @test eltype(aconc) == Vector{Int}

        a = fill([1,1], 100, 50)
        b = [rem(i.I[3], 5) == 0 ? DiskArrays.MissingTile([0,0]) : a for i in CartesianIndices((1, 1, 100))]
        b[1] = DiskArrays.MissingTile([0,0])
        a_conc = DiskArrays.ConcatDiskArray(b)
        ch = eachchunk(a_conc)
        @test ch.chunks[1] == [1:100]
        @test ch.chunks[2] == [1:50]
        @test ch.chunks[3] === DiskArrays.RegularChunks(1, 0, 100)

        @test all(isequal.(a_conc[2, 2, 1:5], [[0,0], [1,1],[1,1] , [1,1], [0,0]]))
        @test all(isequal.(a_conc[end, end, 95:100], [[0,0], [1,1], [1,1], [1,1],[1,1], [0,0]]))

    end

    @testset "ConcatDiskArray with sized MissingTile (20×40)" begin
        # Grid with sized MissingTile contributing its explicit size
        a = zeros(10, 20)
        b = ones(10, 20) * 2
        c = fill(3.0, 10, 20)
        conc = DiskArrays.ConcatDiskArray(reshape([a, b, c, DiskArrays.MissingTile(0.0, (10, 20))], 2, 2))
        @test size(conc) == (20, 40)
        @test all(isequal.(conc[1:10, 1:20], a))
        @test all(isequal.(conc[11:20, 1:20], b))
        @test all(isequal.(conc[1:10, 21:40], c))
        @test all(isequal.(conc[11:20, 21:40], zeros(10, 20)))
        @test eltype(conc) == Float64
    end

    @testset "MissingTile write error" begin
        a = zeros(10, 20)
        b = ones(10, 20)
        c = fill(3.0, 10, 20)
        conc = DiskArrays.ConcatDiskArray(reshape([a, b, c, DiskArrays.MissingTile(0.0, (10, 20))], 2, 2))
        @test_throws ArgumentError conc[15, 25] = 99.0
    end

    @testset "MissingTile grid conflict error" begin
        # MissingTile with a size that conflicts with the grid dimensions
        a = zeros(10, 20)
        b = ones(10, 20)
        c = fill(3.0, 10, 20)
        # MissingTile claims size (5, 5) but other tiles are 10×20
        conc = try
            DiskArrays.ConcatDiskArray(reshape([a, b, c, DiskArrays.MissingTile(0.0, (5, 5))], 2, 2))
            :no_error
        catch e
            e
        end
        @test conc isa ArgumentError
    end

    @testset "ConcatDiskArray with missing value error" begin
        a = zeros(10, 20)
        @test_throws ArgumentError DiskArrays.ConcatDiskArray(reshape([a, missing], 2, 1))
    end

end

@testset "Broadcast with length 1 and 0 final dim" begin
    a_disk1 = AccessCountDiskArray(rand(10, 9, 1); chunksize=(5, 3, 1))
    a_disk2 = AccessCountDiskArray(rand(1:10, 1, 9); chunksize=(1, 3))
    s = a_disk1 .+ a_disk2
    @test DiskArrays.eachchunk(s) isa DiskArrays.GridChunks{3}
    @test size(collect(s)) == (10, 9, 1)
    a_disk1 = AccessCountDiskArray(zeros(Int); chunksize=())
    r = ones(Int)
    r .= a_disk1
    @test r[] == 0
end

@testset "Broadcast of a chunked array along singleton and added dimensions" begin
    row = reshape(collect(1.0:3), 1, 3)
    for (a, b) in (
        (ChunkedDiskArray(row; chunksize=(1, 3)), zeros(4, 3)),
        (ChunkedDiskArray(collect(1.0:3); chunksize=(2,)), zeros(3, 4)),
        (ChunkedDiskArray(collect(1.0:3); chunksize=(2,)), zeros(3, 1)),
        (ChunkedDiskArray(reshape(row, 1, 3, 1); chunksize=(1, 2, 1)), zeros(4, 3)),
        (ChunkedDiskArray(ones(1, 3); chunksize=(1, 3)), zeros(0, 3)),
        (ChunkedDiskArray(zeros(1, 0); chunksize=(1, 4)), zeros(5, 0)),
    )
        ref = parent(a) .+ b
        s = a .+ b
        @test sum(c -> prod(map(length, c)), DiskArrays.eachchunk(s); init=0) == length(ref)
        @test collect(s) == ref
        @test (zeros(size(b)) .= a .+ b) == (zeros(size(b)) .= parent(a) .+ b)
    end
    # A zero-dimensional destination takes the element as it is:
    d = Array{Any,0}(undef)
    d .= ChunkedDiskArray([[42]])
    @test d[] == [42]
end

if VERSION >= v"1.7.0"
    @testset "Broadcasted assignment with trailing singleton dimensions" begin
        a1 = rand(10, 9, 1, 1)
        a_disk1 = AccessCountDiskArray(a1)
        s = zeros(10, 9)
        @test begin
            s .= a_disk1
            s == a1[:, :, 1, 1]
        end
    end
end

@testset "Type inference for indexing" begin
    data = rand(1:99, 10, 10, 10)
    a1 = AccessCountDiskArray(data, chunksize=(10, 10, 1))
    @test @inferred a1[:, :, 1] == data[:, :, 1]
    @test @inferred a1[1:3:10, 5, :] == data[1:3:10, 5, :]
    @test @inferred a1[[1, 3], [2, 4], :] == data[[1, 3], [2, 4], :]
    @test @inferred a1[:, CartesianIndex.([(1, 2), (5, 6), (2, 6)])] == data[:, CartesianIndex.([(1, 2), (5, 6), (2, 6)])]
end


@testset "Alignment of temporary and output arrays" begin
    a = AccessCountDiskArray(reshape(1:20, 4, 5, 1); chunksize=(4, 1, 1))
    i = (1:3, :, :)
    di = DiskArrays.DiskIndex(a, i, DiskArrays.NoBatch())
    @test DiskArrays.output_aliasing(di, 3, 3) == :identical
    @test DiskArrays.output_aliasing(di, 2, 3) == :reshapeoutput
    i = (1, :, :)
    di = DiskArrays.DiskIndex(a, i, DiskArrays.NoBatch())
    @test DiskArrays.output_aliasing(di, 2, 2) == :reshapeoutput
    i = ([1, 3], :, :)
    di = DiskArrays.DiskIndex(a, i, DiskArrays.NoBatch())
    @test DiskArrays.output_aliasing(di, 3, 3) == :noalign
    i = (1:3, :)
    di = DiskArrays.DiskIndex(a, i, DiskArrays.NoBatch())
    @test DiskArrays.output_aliasing(di, 2, 2) == :reshapeoutput
    i = (1:3, :, :, 1, 1)
    di = DiskArrays.DiskIndex(a, i, DiskArrays.NoBatch())
    @test DiskArrays.output_aliasing(di, 3, 3) == :identical
end


@testset "Getindex/Setindex with vectors" begin
    a = AccessCountDiskArray(reshape(1:20, 4, 5, 1); chunksize=(4, 1, 1))
    @test a[:, [1, 4], 1] == trueparent(a)[:, [1, 4], 1]
    @test getindex_count(a) == 1

    #Test with empty vectors
    @test a[Int[]] == Int[]
    @test a[:, Int[], :] == zeros(Int, 4, 0, 1)
    @test a[Int[], :, :] == zeros(Int, 0, 5, 1)
    @test getindex_count(a) == 1

    coords = CartesianIndex.([(1, 1, 1), (3, 1, 1), (2, 4, 1), (4, 4, 1)])
    @test a[coords] == trueparent(a)[coords]
    @test_broken getindex_count(a) == 4

    aperm = permutedims(a, (2, 1, 3))
    coordsperm = (x -> CartesianIndex(x.I[[2, 1, 3]])).(coords)
    @test aperm[coordsperm] == a[coords]

    coords = CartesianIndex.([(1, 1), (3, 1), (2, 4), (4, 4)])
    @test a[coords, :] == trueparent(a)[coords, :]
    @test_broken getindex_count(a) == 10

    @test a[3:4, [1, 4], 1] == trueparent(a)[3:4, [1, 4], 1]
    @test_broken getindex_count(a) == 12

    aperm = permutedims(a, (2, 1, 3))
    coordsperm = (x -> CartesianIndex((x.I[[2, 1]]))).(coords)
    @test aperm[coordsperm, :] == a[coords, :]

    #Index with range stride much larger than chunk size
    a = AccessCountDiskArray(reshape(1:100, 20, 5, 1); chunksize=(1, 5, 1))
    @test a[1:9:20, :, 1] == trueparent(a)[1:9:20, :, 1]
    @test getindex_count(a) == 3

    b = AccessCountDiskArray(zeros(4, 5, 1); chunksize=(4, 1, 1))
    b[[1, 4], [2, 5], 1] = ones(2, 2)
    @test_broken setindex_count(b) == 2
    mask = falses(4, 5, 1)
    mask[2, 1] = true
    mask[3, 1] = true
    mask[1, 3] = true
    mask[4, 3] = true
    b[mask] = fill(2.0, 4)
    @test_broken setindex_count(b) == 4

    b = AccessCountDiskArray(zeros(4, 5, 1); chunksize=(4, 1, 1), batchstrategy=DiskArrays.ChunkRead())
    b[1:2:4, 1] = [1, 2]
    @test b.parent[1:3, 1] == [1, 0, 2]
    @test getindex_count(b) == 1
    @test setindex_count(b) == 1

    b = AccessCountDiskArray(zeros(4, 5, 1); chunksize=(4, 1, 1), batchstrategy=DiskArrays.SubRanges(DiskArrays.CanStepRange(), 1.0))
    b[1:2:4, 1] = [1, 2]
    @test b.parent[1:3, 1] == [1, 0, 2]
    @test getindex_count(b) == 0
    @test setindex_count(b) == 1

    #Test for #131
    a = reshape(1:75, 5, 5, 3)
    a1 = AccessCountDiskArray(a)
    i = ([1, 2], [2, 3], :)
    r = a1[i...]
    @test size(r) == (2, 2, 3)
    @test r == a[i...]
    @test getindex_count(a1) == 1
    # This Bool vector is supposed to need batching
    i = Bool[1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1]
    u = UnchunkedDiskArray(rand(275, 305, 36))
    @test u[i, 1, 1][1] == u[findfirst(i), 1, 1]

    # Test for #180
    test_arr = rand(100, 100, 100)
    a180 = AccessCountDiskArray(test_arr; chunksize=(10, 10, 20))

    idx = [rand(1:100)]
    @test all(a180[idx, :, :] .== test_arr[idx, :, :])
    @test all(a180[:, idx, :] .== test_arr[:, idx, :])
    @test all(a180[:, :, idx] .== test_arr[:, :, idx])

    sel = findall(rand(100) .<= 0.5)
    @test all(a180[:, sel, :] .== test_arr[:, sel, :])
    @test all(a180[sel, :, :] .== test_arr[sel, :, :])
    @test all(a180[sel, :, sel] .== test_arr[sel, :, sel])

    bit_sel = rand(100) .> 0.5
    @test all(a180[bit_sel, :, :] .== test_arr[bit_sel, :, :])
    @test all(a180[:, bit_sel, :] .== test_arr[:, bit_sel, :])
    @test all(a180[:, bit_sel, bit_sel] .== test_arr[:, bit_sel, bit_sel])
end



@testset "Vector getindex strategies" begin
    using DiskArrays: NoStepRange, CanStepRange
    a_inner = rand(100)
    inds_sorted = [1, 1, 1, 3, 5, 6, 6, 7, 10, 13, 16, 16, 19, 20]
    inds_unsorted = [7, 5, 1, 16, 1, 10, 20, 6, 19, 1, 13, 6, 3, 16]
    inds_sorted_matrix = reshape(inds_sorted, 7, 2)
    inds_unsorted_matrix = reshape(inds_unsorted, 7, 2)
    a = AccessCountDiskArray(a_inner, chunksize=(10,), batchstrategy=DiskArrays.ChunkRead(NoStepRange(), 0.5))
    b1 = a[inds_sorted]
    @test b1 == a_inner[inds_sorted]
    @test getindex_log(a) == [(1:20,)]
    empty!(a.getindex_log)
    b2 = a[inds_unsorted]
    @test b2 == a_inner[inds_unsorted]
    @test getindex_log(a) == [(1:20,)]
    empty!(a.getindex_log)
    b3 = a[inds_sorted_matrix]
    @test size(b3) == size(a_inner[inds_sorted_matrix])
    @test b3 == a_inner[inds_sorted_matrix]
    @test getindex_log(a) == [(1:20,)]
    empty!(a.getindex_log)
    b4 = a[inds_unsorted_matrix]
    @test b4 == a_inner[inds_unsorted_matrix]
    @test getindex_log(a) == [(1:20,)]
    empty!(a.getindex_log)


    a = AccessCountDiskArray(a_inner, chunksize=(5,), batchstrategy=DiskArrays.ChunkRead(CanStepRange(), 0.8))
    b1 = a[inds_sorted]
    @test b1 == a_inner[inds_sorted]
    @test sort(getindex_log(a)) == [(1:5,), (6:10,), (13:13,), (16:20,)]
    empty!(a.getindex_log)
    b2 = a[inds_unsorted]
    @test b2 == a_inner[inds_unsorted]
    @test sort(getindex_log(a)) == [(1:5,), (6:10,), (13:13,), (16:20,)]
    empty!(a.getindex_log)
    b3 = a[inds_sorted_matrix]
    @test b3 == a_inner[inds_sorted_matrix]
    @test sort(getindex_log(a)) == [(1:5,), (6:10,), (13:13,), (16:20,)]
    empty!(a.getindex_log)
    b4 = a[inds_unsorted_matrix]
    @test b4 == a_inner[inds_unsorted_matrix]
    @test sort(getindex_log(a)) == [(1:5,), (6:10,), (13:13,), (16:20,)]


    a = AccessCountDiskArray(a_inner, chunksize=(10,), batchstrategy=DiskArrays.SubRanges(CanStepRange(), 0.5))
    b1 = a[inds_sorted]
    @test b1 == a_inner[inds_sorted]
    @test getindex_log(a) == [(1:20,)]
    empty!(a.getindex_log)
    b2 = a[inds_unsorted]
    @test b2 == a_inner[inds_unsorted]
    @test getindex_log(a) == [(1:20,)]

    a = AccessCountDiskArray(a_inner, chunksize=(5,), batchstrategy=DiskArrays.SubRanges(CanStepRange(), 0.8))
    b1 = a[inds_sorted]
    @test b1 == a_inner[inds_sorted]
    @test sort(getindex_log(a)) == [(1:2:5,), (6:7,), (10:3:19,), (20:20,)]
    empty!(a.getindex_log)
    b2 = a[inds_unsorted]
    @test b2 == a_inner[inds_unsorted]
    @test sort(getindex_log(a)) == [(1:2:5,), (6:7,), (10:3:19,), (20:20,)]
    empty!(a.getindex_log)
    b3 = a[inds_sorted_matrix]
    @test b3 == a_inner[inds_sorted_matrix]
    @test sort(getindex_log(a)) == [(1:2:5,), (6:7,), (10:3:19,), (20:20,)]
    empty!(a.getindex_log)
    b4 = a[inds_unsorted_matrix]
    @test b4 == a_inner[inds_unsorted_matrix]
    @test sort(getindex_log(a)) == [(1:2:5,), (6:7,), (10:3:19,), (20:20,)]

    a = AccessCountDiskArray(a_inner, chunksize=(5,), batchstrategy=DiskArrays.SubRanges(NoStepRange(), 0.8))
    b1 = a[inds_sorted]
    @test b1 == a_inner[inds_sorted]
    @test sort(getindex_log(a)) == [(1:1,), (3:3,), (5:7,), (10:10,), (13:13,), (16:16,), (19:20,)]
    empty!(a.getindex_log)
    b2 = a[inds_unsorted]
    @test b2 == a_inner[inds_unsorted]
    @test sort(getindex_log(a)) == [(1:1,), (3:3,), (5:7,), (10:10,), (13:13,), (16:16,), (19:20,)]
    empty!(a.getindex_log)
    b3 = a[inds_sorted_matrix]
    @test b3 == a_inner[inds_sorted_matrix]
    @test sort(getindex_log(a)) == [(1:1,), (3:3,), (5:7,), (10:10,), (13:13,), (16:16,), (19:20,)]
    empty!(a.getindex_log)
    b4 = a[inds_unsorted_matrix]
    @test b4 == a_inner[inds_unsorted_matrix]
    @test sort(getindex_log(a)) == [(1:1,), (3:3,), (5:7,), (10:10,), (13:13,), (16:16,), (19:20,)]

    # An unsorted vector whose sorted form is a single (step) range used to
    # size the temporary buffer by the number of ranges (1) instead of the
    # length of the longest range, giving a BoundsError in maybeshrink.
    # Two elements hit it; three happened to work because the counts matched.
    @testset "unsorted vector forming one range" begin
        for (inds, log_step, log_nostep) in (([12, 5], [(5:7:12,)], [(5:5,), (12:12,)]),
                                             ([5, 12], [(5:7:12,)], [(5:5,), (12:12,)]),
                                             ([13, 5, 9], [(5:4:13,)], [(5:5,), (9:9,), (13:13,)]),
                                             ([7, 6, 5], [(5:7,)], [(5:7,)]))
            a = AccessCountDiskArray(a_inner, chunksize=(10,), batchstrategy=DiskArrays.SubRanges(CanStepRange(), 1.0))
            @test a[inds] == a_inner[inds]
            @test sort(getindex_log(a)) == log_step
            a = AccessCountDiskArray(a_inner, chunksize=(10,), batchstrategy=DiskArrays.SubRanges(NoStepRange(), 0.5))
            @test a[inds] == a_inner[inds]
            @test sort(getindex_log(a)) == log_nostep
            a = AccessCountDiskArray(a_inner, chunksize=(10,), batchstrategy=DiskArrays.ChunkRead(CanStepRange(), 1.0))
            @test a[inds] == a_inner[inds]
        end
        # the same along the first axis of a 3D array, as NCDatasets exposes
        # NetCDF variables (they advertise strided reads)
        a3 = reshape(Float32.(1:16*11*7), 16, 11, 7)
        d3 = AccessCountDiskArray(a3, chunksize=(8, 8, 8), batchstrategy=DiskArrays.SubRanges(CanStepRange(), 1.0))
        @test d3[[12, 5], 1:11, :] == a3[[12, 5], 1:11, :]
        @test d3[[12, 5], :, [7, 1]] == a3[[12, 5], :, [7, 1]]
        @test d3[reshape([12, 5, 5, 12], 2, 2), 3, :] == a3[reshape([12, 5, 5, 12], 2, 2), 3, :]
    end
end

@testset "generator" begin
    a = collect(reshape(1:90, 10, 9))
    a_disk = AccessCountDiskArray(a; chunksize=(5, 3))
    @test [aa for aa in a_disk] == a
    #The array has 6 chunks so getindex_count should be 6
    @test getindex_count(a_disk) == 6
    # Filtered generators dont work yet
    @test_broken [aa for aa in a_disk if aa > 40] == [aa for aa in a if aa > 40]
    #Iterator interface tests
    g = Base.Generator(identity, a_disk)
    @test g isa DiskArrays.DiskGenerator
    @test size(g) == (10, 9)
    @test !isempty(g)
    @test length(g) == 90
    @test ndims(g) == 2
    @test keys(g) == CartesianIndices((10, 9))
    # `map` is also read chunk by chunk, but the result is in index order
    a_disk = AccessCountDiskArray(a; chunksize=(5, 3))
    @test map(x -> 2x, a_disk) == 2 .* a
    @test getindex_count(a_disk) == 6
    # Generators are collected specially by specializing `collect` and `map`;
    # the `Base.Generator` constructor must not be extended, as that invalidates
    # compiled code for all `Base.Generator(f, ::Any)` calls
    @test !any(m -> m.module === DiskArrays, methods(Base.Generator))
end

@testset "Array methods" begin
    a = collect(reshape(1:90, 10, 9))
    a_disk = AccessCountDiskArray(a; chunksize=(5, 3))
    ei = eachindex(a_disk)
    @test ei isa DiskArrays.BlockedIndices
    @test length(ei) == 90
    @test eltype(ei) == CartesianIndex{2}
    @test collect(a_disk) == a
    @test Array(a_disk) == a
    @testset "copyto" begin
        x = zero(a)
        @test copyto!(x, a_disk) === x
        @test x == a
        @test copyto!(x, CartesianIndices((1:3, 1:2)), a_disk, CartesianIndices((8:10, 8:9))) === x
        # Test copyto! with zero length index
        x_empty = Matrix{Int64}(undef, 0, 2)
        copyto!(x_empty, CartesianIndices((1:0, 1:2)), a_disk, CartesianIndices((8:7, 8:9)))
        # copyto! with different length should throw an error
        @test_throws ArgumentError copyto!(x, CartesianIndices((1:1, 1:2)), a_disk, CartesianIndices((4:6, 8:9)))
        # 5 arg copyto!
        a_vec = collect(0x00:0x90)
        test_dests = [
            zero(a_vec),
            view(zero(a_vec), 1:10),
            zeros(length(a_vec)), # This tests type conversion
        ]
        for x in test_dests
            local a_disk = AccessCountDiskArray(a_vec; chunksize=(15,))
            x = zero(a_vec)
            @test_throws ArgumentError copyto!(x, 1, a_disk, 1, -1)
            @test copyto!(x, 1, a_disk, 1, 0) === x
            @test copyto!(x, 6, a_disk, 3, 2) === x
            @test x[6] == a_vec[3]
            @test x[7] == a_vec[4]
            @test getindex_count(a_disk) == 1
        end
    end

    @test collect(reverse(a_disk)) == reverse(a)
    @test reverse(view(a_disk, :, 1)) == reverse(a[:, 1])
    @test reverse(view(a_disk, :, 1), 1) == reverse(a[:, 1], 1)
    # ERROR: ArgumentError: Can only subset chunks for sorted indices
    @test reverse(view(a_disk, :, 1), 5) == reverse(a[:, 1], 5)
    @test reverse(view(a_disk, :, 1), 5, 10) == reverse(a[:, 1], 5, 10)
    @test collect(reverse(a_disk)) == collect(reverse(a_disk; dims=:)) ==
          collect(reverse(a_disk; dims=(1, 2))) == reverse(a)
    @test collect(reverse(a_disk; dims=2)) == reverse(a; dims=2)
    @test replace(a_disk, 1 => 2) == replace(a, 1 => 2)
    @test rotr90(a_disk) == rotr90(a)
    @test rotl90(a_disk) == rotl90(a)
    @test rot180(a_disk) == rot180(a)
    @test extrema(a_disk) == extrema(a)
    @test mean(a_disk) == mean(a)
    @test mean(a_disk; dims=1) == mean(a; dims=1)
    @test std(a_disk) == std(a)
    @test median(a_disk) == median(a)
    @test median(a_disk; dims=1) == median(a; dims=1) # Works but very slow
    @test median(a_disk; dims=2) == median(a; dims=2) # Works but very slow
    @test vcat(a_disk, a_disk) == vcat(a, a)
    @test hcat(a_disk, a_disk) == hcat(a, a)
    @test cat(a_disk, a_disk; dims=3) == cat(a, a; dims=3)
    @test circshift(a_disk, 2) == circshift(a, 2)
end

@testset "Reshape" begin
    a = reshape(AccessCountDiskArray(reshape(1:20, 4, 5)), 4, 5, 1)
    test_getindex(a)
    a = reshape(AccessCountDiskArray(zeros(Int, 4, 5)), 4, 5, 1)
    test_setindex(a)
    a = reshape(AccessCountDiskArray(zeros(Int, 4, 5)), 4, 5, 1)
    test_view(a)
    a = data -> reshape(AccessCountDiskArray(data; chunksize=(5, 4, 2)), 10, 20, 2, 1)
    test_reductions(a)
    a = reshape(AccessCountDiskArray(reshape(1:20, 4, 5)), 4, 5, 1)
    @test ReshapedDiskArray(a.parent, a.dmap, a.newsize) === a
    # Reshape with existing trailing 1s works
    a = reshape(AccessCountDiskArray(reshape(1:100, 5, 5, 2, 2, 1, 1)), 5, 5, 2, 2, 1, 1, 1)
    @test a[5, 5, 2, 2, 1, 1, 1] == 100
    # Removing singleton dimensions and adding new ones works
    a = ChunkedDiskArray(rand(10, 1, 5), (5, 1, 2))
    ares = reshape(a, (1, 10, 5, 1, 1))
    @test ndims(ares) == 5
    @test size(ares) == (1, 10, 5, 1, 1,)
    @test eachchunk(ares).chunks == (RegularChunks(1, 0, 1), RegularChunks(5, 0, 10), RegularChunks(2, 0, 5), RegularChunks(1, 0, 1), RegularChunks(1, 0, 1))
    @test ares[1, :, :, 1, 1] == a[:, 1, :]
    ares[1, 1:5, 1, 1, 1] = 1.0:5.0
    @test ares[1, 1:5, 1, 1, 1] == 1.0:5.0
    adrop = dropdims(a; dims=2)
    @test adrop isa ReshapedDiskArray
    @test size(adrop) == (10, 5)
    @test adrop[:, :] == a[:, 1, :]
end

import Base.PermutedDimsArrays.invperm
@testset "Permutedims" begin
    p = (3, 1, 2)
    ip = invperm(p)
    a = permutedims(AccessCountDiskArray(permutedims(reshape(1:20, 4, 5, 1), ip)), p)
    test_getindex(a)
    a = PermutedDimsArray(AccessCountDiskArray(zeros(Int, 5, 1, 4)), p)
    test_setindex(a)
    a = permutedims(AccessCountDiskArray(zeros(Int, 5, 1, 4)), p)
    test_view(a)
    f = data -> permutedims(AccessCountDiskArray(permutedims(data, ip); chunksize=(4, 2, 5)), p)
    test_reductions(f)
    a_disk1 = permutedims(AccessCountDiskArray(rand(9, 2, 10); chunksize=(3, 2, 5)), p)
    test_broadcast(a_disk1)

    @testset "ConstructionBase works on PermutedDiskArray" begin
        v = ones(Int, 10, 2, 2)
        av = ConstructionBase.setproperties(a, (; parent=v))
        @test parent(av) === v
    end
end

@testset "Unchunked String arrays" begin
    a = reshape(1:200000, 200, 1000)
    b = string.(a)
    c = collect(Union{Int,Missing}, a)

    DiskArrays.default_chunk_size[] = 100
    DiskArrays.fallback_element_size[] = 100
    @test DiskArrays.estimate_chunksize(a) == DiskArrays.GridChunks(a, (200, 1000))
    @test DiskArrays.eachchunk(a) == DiskArrays.GridChunks(a, (200, 1000))
    @test DiskArrays.estimate_chunksize(b) == DiskArrays.GridChunks(b, (200, 1000))
    @test DiskArrays.eachchunk(b) == DiskArrays.GridChunks(b, (200, 1000))
    @test DiskArrays.estimate_chunksize(c) == DiskArrays.GridChunks(c, (200, 1000))
    @test DiskArrays.eachchunk(c) == DiskArrays.GridChunks(c, (200, 1000))
    DiskArrays.default_chunk_size[] = 1
    @test DiskArrays.estimate_chunksize(a) == DiskArrays.GridChunks(a, (200, 625))
    @test DiskArrays.eachchunk(a) == DiskArrays.GridChunks(a, (200, 625))
    @test DiskArrays.estimate_chunksize(b) == DiskArrays.GridChunks(b, (200, 50))
    @test DiskArrays.eachchunk(b) == DiskArrays.GridChunks(b, (200, 50))
    @test DiskArrays.estimate_chunksize(c) == DiskArrays.GridChunks(c, (200, 625))
    @test DiskArrays.eachchunk(c) == DiskArrays.GridChunks(c, (200, 625))
    DiskArrays.fallback_element_size[] = 1000
    @test DiskArrays.estimate_chunksize(a) == DiskArrays.GridChunks(a, (200, 625))
    @test DiskArrays.eachchunk(a) == DiskArrays.GridChunks(a, (200, 625))
    @test DiskArrays.estimate_chunksize(b) == DiskArrays.GridChunks(b, (200, 5))
    @test DiskArrays.eachchunk(b) == DiskArrays.GridChunks(b, (200, 5))
    @test DiskArrays.estimate_chunksize(c) == DiskArrays.GridChunks(c, (200, 625))
    @test DiskArrays.eachchunk(c) == DiskArrays.GridChunks(c, (200, 625))
    # three dimensions, the limit falling inside the middle one, and no allocations
    DiskArrays.default_chunk_size[] = 1
    DiskArrays.fallback_element_size[] = 100
    @test DiskArrays.estimate_chunksize((200, 1000, 7), 8) == DiskArrays.GridChunks((200, 1000, 7), (200, 625, 1))
    @test DiskArrays.estimate_chunksize((3, 20, 5), 8) == DiskArrays.GridChunks((3, 20, 5), (3, 20, 5))
    DiskArrays.estimate_chunksize((3, 20, 5), 8)
    @test (@allocated DiskArrays.estimate_chunksize((3, 20, 5), 8)) == 0
    v = view(zeros(10, 20, 5), 1:3, :, :)
    DiskArrays.eachchunk(v)
    @test (@allocated DiskArrays.eachchunk(v)) == 0
    DiskArrays.fallback_element_size[] = 1000   # as the testset left it before these additions
end

@testset "element_size" begin
    old = DiskArrays.fallback_element_size[]
    DiskArrays.fallback_element_size[] = 100
    @test DiskArrays.element_size(Float64) == 8
    @test DiskArrays.element_size(Int32) == 4
    @test DiskArrays.element_size(Union{Missing,Float32}) == 4
    @test DiskArrays.element_size(String) == 100
    @test DiskArrays.element_size(Union{Missing,String}) == 100
    @test DiskArrays.element_size(Any) == 100
    @test DiskArrays.element_size(zeros(Int16, 3, 3)) == 2
    @test DiskArrays.element_size(Union{Missing,Int16}[1, missing]) == 2
    @test DiskArrays.element_size(["a", "bb"]) == 100
    DiskArrays.fallback_element_size[] = 7
    @test DiskArrays.element_size(String) == 7
    @test DiskArrays.element_size(["a", "bb"]) == 7
    DiskArrays.fallback_element_size[] = old
end

@testset "Mixed size chunks" begin
    a1 = AccessCountDiskArray(zeros(24, 16); chunksize=(1, 1))
    a2 = AccessCountDiskArray((2:25) * vec(1:16)'; chunksize=(1, 2))
    a3 = AccessCountDiskArray((3:26) * vec(1:16)'; chunksize=(3, 4))
    a4 = AccessCountDiskArray((4:27) * vec(1:16)'; chunksize=(6, 8))
    v1 = view(AccessCountDiskArray((1:30) * vec(1:21)'; chunksize=(5, 7)), 3:26, 2:17)
    v2 = view(AccessCountDiskArray((1:30) * vec(1:21)'; chunksize=(5, 7)), 4:27, 3:18)
    a1 .= a2
    @test Array(a1) == Array(a2)
    a1 .= a3
    @test all(Array(a1) .== Array(a3))
    a1 .= a4
    @test all(Array(a1) .== Array(a4))
    a4 .= a3
    @test all(Array(a4) .== Array(a3))
    a3 .= a2
    @test all(Array(a3) .== Array(a2))

    a1 .= v1
    @test all(Array(a1) .== (3:26) * vec(2:17)')
    a1 .= v2
    @test all(Array(a1) .== (4:27) * vec(3:18)')

    # TODO Chunks that don't align at all - need to work out 
    # how to choose the smallest chunks to read twice, and when
    # to just ignore the chunks and load the whole array.
    # a2 .= v1
    # @test all(Array(a2) .== (3:26) * vec(2:17)')
    # a2 .= v2
    # @test all(Array(a2) .== (4:27) * vec(3:18)')
end

struct TestArray{T,N} <: AbstractArray{T,N} end

@testset "All macros apply" begin
    DiskArrays.@implement_getindex TestArray
    DiskArrays.@implement_setindex TestArray
    DiskArrays.@implement_broadcast TestArray
    DiskArrays.@implement_iteration TestArray
    DiskArrays.@implement_reshape TestArray
    DiskArrays.@implement_array_methods TestArray
    DiskArrays.@implement_permutedims TestArray
    DiskArrays.@implement_subarray TestArray
    @test DiskArrays.isdisk(TestArray) == true
    DiskArrays.@implement_diskarray TestArray
    @test DiskArrays.isdisk(TestArray) == true

end

# issue #123

mutable struct ResizableArray{T,N} <: AbstractArray{T,N}
    A::AbstractArray{T,N}
end

Base.size(RA::ResizableArray) = size(RA.A)
Base.getindex(RA::ResizableArray, inds...) = getindex(RA.A, inds...)
Base.checkbounds(::Type{Bool}, RA::ResizableArray, inds...) = all(minimum.(inds) .> 0)
function Base.setindex!(RA::ResizableArray{T,N}, value, inds::Vararg{Int,N}) where {T,N}
    sz = max.(size(RA), inds)
    if sz != size(RA)
        # grow
        oldA = RA.A
        RA.A = Array{T,N}(undef, sz)
        RA.A[axes(oldA)...] = oldA
    end
    RA.A[inds...] = value
end

@testset "Resizable arrays" begin
    a = ResizableArray(Vector{Int}(undef, 0))
    @test size(a) == (0,)
    a[1:5] = 1:5
    @test a == 1:5
    @test size(a) == (5,)

    b = ResizableArray(Vector{Int}(undef, 0))
    b1 = AccessCountDiskArray(b, chunksize=(5,))
    @test size(b1) == (0,)
    b1[1:5] = 1:5
    @test b1 == 1:5
    @test size(b1) == (5,)
    @test setindex_count(b1) == 1

    c = ResizableArray(Matrix{Int}(undef, (0, 0)))
    c1 = AccessCountDiskArray(c, chunksize=(5, 5))
    @test size(c1) == (0, 0)
    c1[1:5, 1:5] = ones(Int, 5, 5)
    @test c1 == ones(Int, 5, 5)
    @test size(c1) == (5, 5)
    @test setindex_count(c1) == 1
end

@testset "Cached arrays" begin

    for mm in (false, true)
        M = (1:300) * (1:1200)'
        A = cat(M, M, M, M; dims=3)
        ch = ChunkedDiskArray(A, (128, 128, 2))
        ca = DiskArrays.CachedDiskArray(ch; maxsize=5, mmap=mm)
        # Read the original
        @test sum(ca) == sum(ch)
        length(ca.cache)

        ca = DiskArrays.cache(ch; maxsize=5)
        @test sum(ca) == sum(ch)

        @test ca[:, :, 1] == A[:, :, 1]
        @test ca[:, :, 2] == A[:, :, 2]
        @test ca[:, :, 2] == A[:, :, 3]
        @test ca[:, :, 2] == A[:, :, 4]
        @test ca[:, 1, 1] == ch[:, 1, 1]
        @test ca[:, 2, 1] == ch[:, 2, 1]
        @test ca[:, 3, 1] == ch[:, 3, 1]
        @test ca[:, 200, 1] == ch[:, 200, 1]
        @test ca[200, :, 1] == ch[200, :, 1]
        # Test scalar indexing is not checked for CachedDiskArray
        @test ca[200, 1, 1] == ch[200, 1:1, 1][1]
    end
end

@testset "Padded disk arrays" begin
    M = (1:100) * (1:120)'
    A = cat(M, 2M, 3M, 4M; dims=3)
    ch = ChunkedDiskArray(A, (128, 128, 2))
    pa = DiskArrays.pad(ch, ((10, 20), (30, 40), (1, 2)); fill=999)
    @test size(pa) == (130, 190, 7)
    # All outside
    @test all(==(999), pa[1:10, 1:30, 1:1])
    # All inside
    @test pa[11:20, 31:40, 3:4] == ch[1:10, 1:10, 2:3]
    @testset "Overlapping lower" begin
        regions = pa[10:20, 30:40, 1:2]
        testdata = copy(regions) .= 999
        testdata[2:11, 2:11, 2:2] .= ch[1:10, 1:10, 1:1]
        @test regions == testdata
    end
    @testset "Overlapping upper" begin
        regions = pa[101:120, 141:160, 5:7]
        testdata = copy(regions) .= 999
        testdata[1:10, 1:10, 1:1] .= ch[91:100, 111:120, 4:4]
        @test regions == testdata
    end
    @testset "offsets larger than chunks" begin
        pa1 = DiskArrays.pad(ch, ((201, 147), (390, 33), (1, 2)); fill=1)
        @test sum(pa1) == prod(size(pa1)) + sum(ch) - prod(size(ch))
    end
    @testset "_pad_offset" begin
        c1 = DiskArrays.RegularChunks(10, 0, 100)
        @test DiskArrays._pad_offset(c1, (5, 2)) == DiskArrays.RegularChunks(10, 5, 107)
        @test DiskArrays._pad_offset(c1, (30, 2)) == DiskArrays.RegularChunks(10, 0, 132)
        @test DiskArrays._pad_offset(c1, (10, 10)) == DiskArrays.RegularChunks(10, 0, 120)
        @test DiskArrays._pad_offset(c1, (0, 0)) == c1

        c2 = DiskArrays.IrregularChunks(chunksizes=[10, 10, 20, 30, 40])
        #The following test would assume padding ends up in a separate chunk:
        @test DiskArrays._pad_offset(c2, (5, 5)) == DiskArrays.IrregularChunks(chunksizes=[5, 10, 10, 20, 30, 40, 5])
        @test DiskArrays._pad_offset(c2, (0, 0)) == c2
    end
end

@testset "Range subset identification" begin
    inds = [1, 2, 2, 3, 5, 6, 7, 10, 10]
    readranges, offsets = DiskArrays.find_subranges_sorted(inds, false)
    @test readranges == [1:3, 5:7, 10:10]
    @test offsets == [1:4, 5:7, 8:9]
    inds = [1, 1, 1, 3, 5, 6, 6, 7, 10, 13, 16, 16, 19, 20]
    readranges, offsets = DiskArrays.find_subranges_sorted(inds, false)
    @test readranges == [1:1, 3:3, 5:7, 10:10, 13:13, 16:16, 19:20]
    @test offsets == [1:3, 4:4, 5:8, 9:9, 10:10, 11:12, 13:14]
    readranges, offsets = DiskArrays.find_subranges_sorted(inds, true)
    @test readranges == [1:2:5, 6:7, 10:3:19, 20:20]
    @test offsets == [1:5, 6:8, 9:13, 14:14]
end

@testset "Show not indexing" begin
    A = AccessCountDiskArray(rand(19, 10))
    sprint(show, MIME("text/plain"), A)
    @test getindex_count(A) == 0
    sprint(show, [A, A])
    @test getindex_count(A) == 0
end

@testset "Show Gridchunks" begin
    chunks = DiskArrays.GridChunks((10,10,10), (2,2,3))
    sp = sprint(show, MIME("text/plain"), chunks)
    @test occursin("5×5×4", sp)
    @test occursin("(1:2", sp)
    @test occursin("10:10)", sp)
    @test (@capture_out show(IOBuffer(), chunks)) == ""
    @test repr(chunks) == """
        GridChunks(
            RegularChunks(2, 0, 10),
            RegularChunks(2, 0, 10),
            RegularChunks(3, 0, 10),
        )"""
end

@testset "Show RegularChunks" begin
    regularchunks = DiskArrays.RegularChunks(10,0,20)
    sr = sprint(show, MIME("text/plain"), regularchunks)
    @test occursin("2-element", sr)
    @test occursin("RegularChunks", sr)
    @test occursin("1:10", sr)
end

@testset "Map over indices correctly" begin
    # This is a regression test for issue #144
    # `map` should always work over the correct indices,
    # especially since we overload generators to `DiskArrayGenerator`.

    data = [i + j for i in 1:200, j in 1:100]
    da = AccessCountDiskArray(data, chunksize=(10, 10))
    @test map(identity, da) == data
    @test all(map(identity, da) .== data)

    # Make sure that type inference works
    @inferred Matrix{Int} map(identity, da)
    @inferred Matrix{Float64} map(x -> x * 5.0, da)
end

@testset "identity function" begin
    a = ChunkedDiskArray(1:10 .> 3; chunksize=(3,))
    for fname in [:sum, :prod, :all, :any, :minimum, :maximum, :count]
        @eval out = @capture_out @trace $fname($a) DiskArrays
        @test occursin("DiskGenerator", out) == false
    end
    @test count(a) + count(!, a) == length(a)
end

@testset "unique" begin
    a = ChunkedDiskArray((1:100) .& 7, chunksize=(9,))
    out = @capture_out @trace unique(a) DiskArrays
    @test occursin("_iterate_disk", out) == false
    @test length(unique(a)) == length(unique(identity, a)) == 8
    @test unique(x->x>3, a) == [1,4]
end

@testset "type stable DiskIndex" begin
    a = AccessCountDiskArray(reshape(1:96, 2, 3, 4, 2, 2, 1), chunksize=(2, 2, 2, 2, 2, 1))
    a_view3 = @view a[:, 1:2, 2:4, 1, 1, 1]
    a_view4 = @view a[:, 1:2, 2:4, :, 1, 1]
    a_view5 = @view a[:, 1:2, 2:4, :, :, 1]
    a_view6 = @view a[:, 1:2, 2:4, :, :, :]

    @inferred DiskArrays.DiskIndex(a_view3, (1:1, 1:1, 1:1), DiskArrays.NoBatch()) #DiskArrays.DiskIndex
    @inferred DiskArrays.DiskIndex(a_view4, (1:1, 1:1, 1:1, 1:1), DiskArrays.NoBatch()) #DiskArrays.DiskIndex
    @inferred DiskArrays.DiskIndex(a_view5, (1:1, 1:1, 1:1, 1:1, 1:1), DiskArrays.NoBatch()) #DiskArrays.DiskIndex
    @inferred DiskArrays.DiskIndex(a_view6, (1:1, 1:1, 1:1, 1:1, 1:1, 1:1), DiskArrays.NoBatch()) #DiskArrays.DiskIndex
end


@testset "test broadcast over strings" begin
    a = UnchunkedDiskArray(["a", "b", "c"])
    @test all(a .== ["a", "b", "c"])
end
                
@testset "mockchunks" begin
    a =UnchunkedDiskArray(rand(10,10))
    chunks = DiskArrays.RegularChunks.((5,5), (0,0), (10,10))
    gchunks = DiskArrays.GridChunks(chunks)
    a_chunked = DiskArrays.mockchunks(a, gchunks)
    @test a_chunked isa DiskArrays.MockChunkedDiskArray
    @test size(DiskArrays.eachchunk(a_chunked)) == (2,2)
    a_chunked_2 = DiskArrays.mockchunks(a, (2,2))
    @test DiskArrays.haschunks(a_chunked_2) isa DiskArrays.Chunked
    @test size(DiskArrays.eachchunk(a_chunked_2)) == (5,5)
end

@testset "TiledChunkArray" begin
    tiles = [fill(10x+y, 10,10) for x in 1:9, y in 1:9]
    a = DiskArrays.TiledDiskArray((x,y) -> tiles[x,y], Int, (9,9), (10,10))

    @test size(a) == (90, 90)
    @test ndims(a) == 2
    @test eltype(a) == Int
    @test DiskArrays.haschunks(a) == DiskArrays.Chunked()

    ec = eachchunk(a)
    @test ec isa DiskArrays.GridChunks
    @test size(ec) == (9, 9)

    # Chunk indexing (OneBasedChunks)
    c11 = a[DiskArrays.ChunkIndex(CartesianIndex(1, 1))]
    @test c11 == tiles[1, 1]
    @test size(c11) == (10, 10)

    c99 = a[DiskArrays.ChunkIndex(CartesianIndex(9, 9))]
    @test c99 == tiles[9, 9]

    c25 = a[DiskArrays.ChunkIndex(CartesianIndex(2, 5))]
    @test c25 == tiles[2, 5]

    c_offset = a[DiskArrays.ChunkIndex(CartesianIndex(2, 3); offset=true)]
    @test sum(c_offset) == sum(tiles[2, 3])
    @test axes(c_offset)[1] == 11:20
    @test axes(c_offset)[2] == 21:30
    @test c_offset[11, 21] == tiles[2, 3][1, 1]

    # Scalar getindex
    @test a[1, 1] == 11
    @test a[10, 10] == 11
    @test a[11, 1] == 21
    @test a[1, 11] == 12
    @test a[90, 90] == 99
    @test a[50, 50] == 55
    @test_throws BoundsError a[0, 1]
    @test_throws BoundsError a[91, 1]

    # Slice getindex (exercises readblock! path)
    @test a[1:10, 1:10] == tiles[1, 1]
    @test a[11:20, 1:10] == tiles[2, 1]
    @test a[1:10, 11:20] == tiles[1, 2]
    @test a[1:20, 1:10] == vcat(tiles[1, 1], tiles[2, 1])
    @test a[1:10, 1:20] == hcat(tiles[1, 1], tiles[1, 2])
    @test a[:, 1] == repeat(11:10:91, inner=10)

    # CartesianIndex
    @test a[CartesianIndex(50, 50)] == 55
    @test a[CartesianIndex(1, 1)] == 11
    @test a[CartesianIndex(90, 90)] == 99

    # Cross-tile slice (spans 4 tiles)
    cross = a[5:15, 5:15]
    @test size(cross) == (11, 11)
    @test cross[1:6, 1:6] == tiles[1, 1][5:10, 5:10]
    @test cross[7:11, 1:6] == tiles[2, 1][1:5, 5:10]
    @test cross[1:6, 7:11] == tiles[1, 2][5:10, 1:5]
    @test cross[7:11, 7:11] == tiles[2, 2][1:5, 1:5]

    # Linear indexing (column-major: cols 1-10 use tile(1..9,1), cols 11-20 use tile(1..9,2), ...)
    @test a[:] == reduce(vcat, [repeat(repeat((10+y):10:(90+y), inner=10), 10) for y in 1:9])

    # 1D TiledDiskArray
    tiles1d = [fill(i, 5) for i in 1:4]
    a1d = DiskArrays.TiledDiskArray((x,) -> tiles1d[x], Int, (4,), (5,))
    @test size(a1d) == (20,)
    @test ndims(a1d) == 1
    @test eltype(a1d) == Int
    @test DiskArrays.haschunks(a1d) == DiskArrays.Chunked()
    @test size(eachchunk(a1d)) == (4,)
    @test a1d[1] == 1
    @test a1d[5] == 1
    @test a1d[6] == 2
    @test a1d[20] == 4
    @test_throws BoundsError a1d[0]
    @test_throws BoundsError a1d[21]
    @test a1d[1:5] == tiles1d[1]
    @test a1d[6:10] == tiles1d[2]
    @test a1d[11:15] == tiles1d[3]
    @test a1d[16:20] == tiles1d[4]
end

@testset "ChunkIndex" begin
    data = reshape(1:20, 4, 5)
    a = AccessCountDiskArray(data, chunksize=(2, 2))
    a[ChunkIndex(2, 2)] == a[eachchunk(a)[2, 2]...]
    a[ChunkIndex(2, 3)] == a[eachchunk(a)[2, 3]...]
    @test_throws BoundsError a[ChunkIndex(0, 1)]
    @test_throws BoundsError a[ChunkIndex(3, 1)]
    @test_throws BoundsError a[ChunkIndex(1, 4)]

    chunkinds = ChunkIndices(a)
    @test size(chunkinds) == (2, 3)
    @test eltype(chunkinds) == ChunkIndex{2,DiskArrays.OneBasedChunks}
    @test chunkinds[1, 1] == ChunkIndex(1, 1)

    a_offset = a[ChunkIndex(2, 2, offset=true)]
    @test a_offset isa DiskArrays.OffsetArray
    @test size(a_offset) == (2, 2)
    @test a_offset[3:4, 3:4] == a[3:4, 3:4]

    chunkinds_offset = ChunkIndices(a, offset=true)
    @test size(chunkinds_offset) == (2, 3)
    @test eltype(chunkinds_offset) == ChunkIndex{2,DiskArrays.OffsetChunks}
    @test chunkinds_offset[1, 1] == ChunkIndex(1, 1, offset=true)
end

@testset "RangeIndex reads ranges in blocks" begin
    r = DiskArrays.RangeIndex(1:2, 6:8)
    @test collect(r) == [1, 2, 6, 7, 8]
    @test extrema(r) == (1, 8)
    @test to_indices(zeros(8, 8), (r, 2)) == ([1, 2, 6, 7, 8], 2) && to_indices(1:8, (r,))[1] isa Vector{Int}
    @test to_indices(view(zeros(8), :), (r,))[1] isa DiskArrays.RangeIndex
    @test checkbounds(Bool, zeros(8), r) && !checkbounds(Bool, zeros(7), r)
    @test r[2:4] == DiskArrays.RangeIndex(2:2, 6:7) && r[2:4] isa DiskArrays.RangeIndex
    @test r[3:3] == DiskArrays.RangeIndex(6:6) && isempty(r[2:1])
    @test_throws BoundsError r[6]
    @test_throws ArgumentError DiskArrays.RangeIndex(6:8, 1:2)
    @test_throws ArgumentError DiskArrays.RangeIndex(1:3, 2:4)
    @test_throws ArgumentError DiskArrays.RangeIndex(1:0, 2:4)
    m = reshape(collect(1:64), 8, 8)
    # Batched (density_threshold=1.0 batches any gap): ChunkRead joins ranges in the same chunk,
    # SubRanges reads each range, adjacent ranges always join
    for (chunksize, batchstrategy, reads) in (
            ((8, 8), DiskArrays.ChunkRead(density_threshold=1.0), [1:8]),
            ((4, 8), DiskArrays.ChunkRead(density_threshold=1.0), [1:2, 6:8]),
            ((2, 1), DiskArrays.ChunkRead(density_threshold=1.0), [1:2, 6:8]),
            ((8, 8), DiskArrays.SubRanges(density_threshold=1.0), [1:2, 6:8]))
        a = AccessCountDiskArray(copy(m); chunksize, batchstrategy)
        @test a[r, 2] == m[collect(r), 2]
        @test getindex_log(a) == [(rd, 2:2) for rd in reads]
        @test a[r, r[1:3]] == m[collect(r), collect(r[1:3])]
        @test a[2:3, r] == m[2:3, collect(r)]
        @test view(a, r, 1:2)[2:4, :] == m[[2, 6, 7], 1:2]
        a[r, 3] = 1:5
        @test setindex_log(a) == [(rd, 3:3) for rd in reads]
        @test a[:, 3] == [1, 2, 19, 20, 21, 3, 4, 5]
        empty!(getindex_log(a))
        @test a[DiskArrays.RangeIndex(1:3, 4:5), 1] == m[1:5, 1] && getindex_log(a) == [(1:5, 1:1)]
    end
    # Dense enough for the default threshold, the hull is read in one block, as for a vector
    for batchstrategy in (DiskArrays.ChunkRead(), DiskArrays.SubRanges(), DiskArrays.NoBatch())
        a = AccessCountDiskArray(copy(m); chunksize=(2, 8), batchstrategy)
        @test a[r, 2] == m[collect(r), 2] && getindex_log(a) == [(1:8, 2:2)]
        @test DiskArrays.need_batch(a, (r, 2)) == DiskArrays.need_batch(a, (collect(r), 2))
        s = DiskArrays.RangeIndex(1:1, 8:8)
        @test DiskArrays.need_batch(a, (s, 2)) == DiskArrays.need_batch(a, (collect(s), 2))
    end
    # A range spanning chunks joins the next range in its last chunk
    s = DiskArrays.RangeIndex(1:5, 7:8)
    @test DiskArrays.group_ranges(s.ranges, DiskArrays.RegularChunks(4, 0, 8), DiskArrays.ChunkRead()) == [1:2]
    @test DiskArrays.group_ranges(s.ranges, DiskArrays.RegularChunks(4, 0, 8), DiskArrays.SubRanges()) == [1:1, 2:2]
    # 1-d
    v = AccessCountDiskArray(collect(1:10); chunksize=(2,), batchstrategy=DiskArrays.ChunkRead(density_threshold=1.0))
    @test v[r] == [1, 2, 6, 7, 8] && getindex_log(v) == [(1:2,), (6:8,)]
end
