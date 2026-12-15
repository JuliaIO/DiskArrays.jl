"""
    SubDiskArray <: AbstractDiskArray

Abstract supertype for a view of an AbstractDiskArray
"""
abstract type AbstractSubDiskArray{T,N,P,I,L} <: AbstractDiskArray{T,N} end

"""
    SubDiskArray <: AbstractDiskArray

A replacement for `Base.SubArray` for disk arrays, returned by `view`.
"""
struct SubDiskArray{T,N,P,I,L} <: AbstractSubDiskArray{T,N,P,I,L}
    v::SubArray{T,N,P,I,L}
end

# Base methods
subarray(a::SubDiskArray) = a.v
function Base.view(a::T, i...) where T<:AbstractSubDiskArray 
    basetype = Base.typename(T).wrapper
    basetype(view(subarray(a), i...))
end
Base.view(a::AbstractSubDiskArray, i::CartesianIndices) = view(a, i.indices...)
Base.size(a::AbstractSubDiskArray) = size(subarray(a))
Base.parent(a::AbstractSubDiskArray) = parent(subarray(a))
Base.parentindices(a::AbstractSubDiskArray) = parentindices(subarray(a))

_replace_colon(s, ::Colon) = Base.OneTo(s)
_replace_colon(s, r) = r

# Diskarrays.jl interface
function readblock!(a::AbstractSubDiskArray, aout, i::OrdinalRange...)
    pinds = parentindices(view(a, i...))
    getindex_disk!(aout, parent(a), pinds...)
end
function writeblock!(a::AbstractSubDiskArray, v, i::OrdinalRange...)
    pinds = parentindices(view(a, i...))
    setindex_disk!(parent(a), v, pinds...)
end
haschunks(a::AbstractSubDiskArray) = haschunks(parent(a))
eachchunk(a::AbstractSubDiskArray) = eachchunk_view(haschunks(parent(a)), a)

function eachchunk_view(::Chunked, vv)
    pinds = parentindices(vv)
    if any(ind -> !isa(ind, Union{Int,AbstractRange,Colon,AbstractVector{<:Integer}}), pinds)
        throw(ArgumentError("Unable to determine chunksize for view of type $(typeof.(pinds))."))
    end
    chunksparent = eachchunk(parent(vv))
    newchunks = map(chunksparent.chunks, pinds) do ch, pi
        pi isa Integer ? nothing : subsetchunks(ch, pi)
    end
    filteredchunks = reduce(newchunks; init=()) do acc, x
        isnothing(x) ? acc : (acc..., x)
    end
    return GridChunks(filteredchunks...)
end
eachchunk_view(::Unchunked, a) = estimate_chunksize(a)

function view_disk(A, I...)
    @inline
    # Modified from Base.view
    J = to_indices(A, I)
    @boundscheck checkbounds(A, J...)
    J′ = @static if isdefined(Base, :rm_singleton_indices)
        Base.rm_singleton_indices(ntuple(Returns(true), Val(ndims(A))), J...)
    else
        # Julia 1.9's view drops trailing singleton integer indices after checking bounds.
        n = ndims(A)
        length(J) > n && J[(n + 1):end] isa Tuple{Vararg{Int}} ? J[1:n] : J
    end
    return SubDiskArray(Base.unsafe_view(A, J′...))
end

# A linear range can cross rows and higher-dimensional slices of its parent.
struct VecDiskArray{T,A<:AbstractArray{T}} <: AbstractDiskArray{T,1}
    parent::A
end
Base.parent(a::VecDiskArray) = a.parent
Base.size(a::VecDiskArray) = (length(parent(a)),)
haschunks(a::VecDiskArray) = haschunks(parent(a))

# The block indexer needs a grid. Backends can instead expose an iterator
# of rectangles. Use the first rectangle's shape and forward block I/O.
struct VecIndexParent{T,N,A<:AbstractArray{T,N},C<:GridChunks} <: AbstractDiskArray{T,N}
    parent::A
    chunks::C
end
Base.size(a::VecIndexParent) = size(a.parent)
eachchunk(a::VecIndexParent) = a.chunks
haschunks(::VecIndexParent) = Chunked()
function readblock!(a::VecIndexParent, out, r::AbstractUnitRange...)
    return readblock!(a.parent, out, r...)
end
function writeblock!(a::VecIndexParent, src, r::AbstractUnitRange...)
    return writeblock!(a.parent, src, r...)
end

function _vec_index_parent(a)
    chunks = eachchunk(a)
    chunks isa GridChunks && return a
    return VecIndexParent(a, GridChunks(a, size(CartesianIndices(first(chunks)))))
end

function eachchunk(a::VecDiskArray)
    isempty(a) && return GridChunks((0,), (1,))
    n = prod(approx_chunksize(eachchunk(_vec_index_parent(parent(a)))); init=1)
    return GridChunks(size(a), (n,))
end

# A whole-array transfer is already one rectangle. For a partial transfer,
# the disk indexer groups Cartesian positions into blocks of the parent.
_vec_indices(a, r) = r == Base.OneTo(length(a)) ? Colon() : view(CartesianIndices(a), r)
function readblock!(a::VecDiskArray, out, r::OrdinalRange)
    isempty(r) && return nothing
    p = _vec_index_parent(parent(a))
    return getindex_disk!(out, p, _vec_indices(p, r))
end
function writeblock!(a::VecDiskArray, src, r::OrdinalRange)
    isempty(r) && return nothing
    # A source view can share storage across multiple parent blocks.
    values = src isa Array && step(r) == 1 ? src : collect(src)
    p = _vec_index_parent(parent(a))
    return setindex_disk!(p, values, _vec_indices(p, r))
end

# A shifted or repeated index can read from a later batch of its own source.
function setindex_disk_batch!(a::VecDiskArray, src::AbstractArray, indices)
    return invoke(
        setindex_disk_batch!,
        Tuple{AbstractArray,AbstractArray,Any},
        a,
        collect(src),
        indices,
    )
end

vec_disk(a) = VecDiskArray(a)
vec_disk(a::AbstractVector) = view(a, :)
vec_disk(a::AbstractArray{<:Any,0}) = reshape_disk(a, (1,))

# Implementaion macro
macro implement_subarray(t)
    t = esc(t)
    quote
        @inline Base.view(a::$t, i...) = view_disk(a, i...)
        Base.vec(a::$t) = vec_disk(a)
    end
end
