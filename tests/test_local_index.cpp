#include <amgcl/backend/builtin.hpp>
#include <cstdint>
#include <stdexcept>

int main() {
    using B = amgcl::backend::builtin<double,int32_t>;
    using Source = amgcl::backend::crs<double,int64_t>;
    auto a = std::make_shared<Source>();
    a->set_size(2,2);
    a->set_nonzeros(2);
    a->ptr[0]=0; a->ptr[1]=1; a->ptr[2]=2;
    a->col[0]=1; a->col[1]=0;
    a->val[0]=2; a->val[1]=3;
    auto v=a->val;
    auto copy=B::copy_matrix(a,{});
    if (a->val!=v || copy->val==v || copy->ptr[2]!=2 || copy->val[1]!=3) return 1;
    auto alias=a;
    auto shared=B::copy_matrix(std::move(alias),{});
    if (shared->val==v || a->val!=v) return 2;
    auto moved=B::copy_matrix(std::move(a),{});
    if (moved->val!=v || moved->col[0]!=1 || moved->val[1]!=3) return 3;
    if (B::copy_matrix(moved,{})!=moved) return 4;
    auto empty=std::make_shared<Source>();
    if (B::copy_matrix(empty,{})->ptr[0]!=0) return 5;
    empty->ncols=static_cast<size_t>(INT32_MAX)+2;
    try { B::copy_matrix(empty,{}); return 6; } catch (const std::runtime_error&) {}
    empty->ncols=0; empty->nnz=static_cast<size_t>(INT32_MAX)+1;
    try { B::copy_matrix(empty,{}); return 7; } catch (const std::runtime_error&) {}
    return 0;
}
