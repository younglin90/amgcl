# 솔버 선택 가이드

[English](SOLVER_GUIDE.md)

문제 종류에 맞는 설정을 고르기 위한 문서입니다. 이 포크에서 추가한 옵션도 함께 다룹니다.
첫 표에서 해당하는 경우를 찾아 설정을 복사하고, 관련된 [주의사항](#주의사항)을 확인하십시오.

추천값은 AVX-512를 지원하는 4코어 컴퓨터에서 대부분 200만 미지수 이하의 생성 행렬로 시험한 결과입니다.
출발점으로 삼고, [실제 행렬에서 두세 가지 설정을 비교](#내-행렬로-시험하기)하십시오.

## 문제 찾기

| 문제 | 솔버 | 조대화 | 완화 | 상세 |
|---|---|---|---|---|
| 확산, 압력 Poisson 방정식 | CG | smoothed aggregation | SPAI0 | [1](#1-확산과-압력-poisson-방정식) |
| 위와 같고 격자가 늘어났거나 계수가 급변 | CG | `line_aggregation` 또는 `classical` | `line`, SPAI0, Chebyshev | [2](#2-늘어난-격자와-계수-급변) |
| 선형 탄성 | CG | 강체 모드를 넣은 smoothed aggregation | ILU0 | [3](#3-선형-탄성) |
| 대류-확산, 수송, 운동량 | BiCGStab | `lair` | SPAI0 | [4](#4-대류와-확산) |
| 행렬이 같고 우변이 여러 개 | 우변이 하나일 때와 같음, 또는 `multi_bicgstab` | 우변이 하나일 때와 같음 | 우변이 하나일 때와 같음 | [5](#5-여러-우변) |
| 시간 전진, 비선형 반복 | 모두 | 모두 | 모두 | [6](#6-이어지는-계산) |
| 속도와 압력을 한 행렬로 풀기 | BiCGStab 또는 FGMRES | Schur 압력 보정 또는 `pressure_transform` | ILU0 | [7](#7-결합계) |
| 다공성 매질의 다상 유동 | BiCGStab | `cpr_drs` 또는 `cptr` | ILU0 | [7](#7-결합계) |
| 여러 MPI 프로세스 | 위와 같음 | 위와 같음 | 위와 같음 | [8](#8-mpi) |
| GPU | 위와 같음 | 위와 같음 | SPAI0, 다중색 DILU | [9](#9-gpu) |

행렬의 성질을 모르면 대칭 양의 정부호는 1번, 나머지는 4번부터 보십시오.

## 기본 프로그램

아래 예제는 모두 이 프로그램의 표시된 부분을 바꾸는 방식입니다. 행렬은 CSR 형식입니다.

```cpp
#include <iostream>
#include <tuple>
#include <vector>

#include <amgcl/backend/builtin_sell.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/cg.hpp>

// The solver works in double precision. The preconditioner stores its matrices
// with 16 bits per value, which takes less memory and time.
typedef amgcl::backend::builtin_sell<double>     SBackend;
typedef amgcl::backend::builtin_sell_bf16<float> PBackend;

// --- Replace from here ---
typedef amgcl::make_solver<
    amgcl::amg<
        PBackend,
        amgcl::coarsening::smoothed_aggregation,
        amgcl::relaxation::spai0
        >,
    amgcl::solver::cg<SBackend>
    > Solver;

void setup(Solver::params &prm) {
    prm.precond.coarsening.aggr.parallel = true;
}
// --- to here ---

// The vector x holds the initial approximation, and then the solution.
bool solve_system(
        ptrdiff_t n,
        const std::vector<ptrdiff_t> &ptr,
        const std::vector<ptrdiff_t> &col,
        const std::vector<double>    &val,
        const std::vector<double>    &rhs,
        std::vector<double>          &x)
{
    auto A = std::tie(n, ptr, col, val);

    Solver::params prm;
    prm.solver.tol     = 1e-8;
    prm.solver.maxiter = 200;
    setup(prm);

    Solver solve(A, prm);

    // The preconditioner only has a rounded matrix, so pass the exact one.
    SBackend::matrix As(A);

    size_t iters;
    double error;
    std::tie(iters, error) = solve(As, rhs, x);

    std::cout << iters << " iterations, residual " << error << std::endl;
    return error <= prm.solver.tol;
}
```

`-O3 -fopenmp`로 컴파일합니다. ILU0는 `-march=native`를 더하면 더 빨라집니다.

### 실행 시 설정

같은 설정을 실행할 때 고를 수도 있습니다. 표시된 부분 대신 아래 코드를 쓰십시오.
`prm`의 자료형 외에 나머지는 그대로입니다.

```cpp
#include <boost/property_tree/ptree.hpp>
#include <amgcl/preconditioner/runtime.hpp>
#include <amgcl/coarsening/runtime.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/solver/runtime.hpp>

typedef amgcl::make_solver<
    amgcl::runtime::preconditioner<PBackend>,
    amgcl::runtime::solver::wrapper<SBackend>
    > Solver;

boost::property_tree::ptree prm;
prm.put("solver.tol", 1e-8);
prm.put("solver.maxiter", 200);
prm.put("solver.type", "cg");
prm.put("precond.coarsening.type", "smoothed_aggregation");
prm.put("precond.coarsening.aggr.parallel", true);
prm.put("precond.relax.type", "spai0");

Solver solve(A, prm);
```

아래 각 경우의 설정은 `이름=값` 형식이며, 하나가 `prm.put()` 한 줄에 해당합니다.
이름을 잘못 쓰면 표준 오류에 경고가 나오고, 솔버는 그 설정 없이 계속 실행됩니다.

### 내 행렬로 시험하기

`solver_sell` 예제는 MatrixMarket 형식의 행렬과 우변, 그리고 같은 형식의 설정을 받습니다.
반복 횟수와 셋업, 풀이 시간을 출력합니다.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DAMGCL_BUILD_EXAMPLES=ON
cmake --build build --target solver_sell
./build/examples/solver_sell -A A.mtx -f b.mtx -p solver.type=cg precond.relax.type=spai0
```

이 예제는 전처리기도 배정밀도로 계산하므로 위의 프로그램이 더 빠릅니다.

## 경우별 설정

### 1. 확산과 압력 Poisson 방정식

위의 프로그램을 그대로 씁니다.

```
solver.type=cg
precond.coarsening.type=smoothed_aggregation
precond.coarsening.aggr.parallel=true
precond.relax.type=spai0
```

병렬 집합화는 균일 격자와 비정렬 격자에서 셋업을 줄입니다. 셀이 강하게 늘어난 격자에서는 끄십시오.

압력이 상수만큼 정해지지 않는 순수 Neumann 문제에서는 우변의 합이 0인지 확인하십시오.

### 2. 늘어난 격자와 계수 급변

1번 설정은 이런 문제에서 반복이 늘어나지만, 격자만 늘어났거나 계수만 급변할 때는 여전히 좋은 선택입니다.
다음 행렬에서는 설정을 바꾸십시오.

| 행렬 | 변경 |
|---|---|
| 강하게 늘어난 격자, 유한체적법 | 아래의 `line_aggregation`과 `line` 완화. 여섯 격자 중 다섯에서 다른 설정 중 가장 빠른 것보다 16~43% 짧았고, 나머지 하나는 비슷했음 |
| 위와 같고 MPI 사용 | 같은 설정. 백엔드도 `builtin_sell<float>`. 프로세스 네 개로 여섯 격자 중 다섯에서 다른 설정 중 가장 빠른 것보다 8~58% 짧았고, 나머지 하나는 비슷했음. 선이 끊기지 않도록 분할기에 연결의 세기를 간선 가중치로 주십시오. 선이 많이 끊기면 이득이 없음 |
| 늘어난 격자와 계수 급변이 함께 있음 | 아래의 `line_aggregation` 또는 `classical` 조대화. 대각으로 스케일한 행렬에는 `classical` |
| 납작한 육면체 유한요소 | Chebyshev 완화: `degree=2`, `optimal=true`, `l1=true`와 `precond.coarsening.aggr.eps_signed=0.32` |

가장 강한 연결 방향으로 변수를 선으로 묶고, 선마다 직접 풉니다. 전처리기의 백엔드가 `builtin_sell_bf16`이 아닌 점에
유의하십시오.

```cpp
#include <amgcl/coarsening/line_aggregation.hpp>
#include <amgcl/relaxation/line.hpp>

typedef amgcl::make_solver<
    amgcl::amg<
        amgcl::backend::builtin_sell<float>,
        amgcl::coarsening::line_aggregation,
        amgcl::relaxation::line
        >,
    amgcl::solver::cg<SBackend>
    > Solver;

void setup(Solver::params &prm) {}
```

```
solver.type=cg
precond.coarsening.type=line_aggregation
precond.relax.type=line
```

늘어난 셀이 없으면 1번과 결과가 같습니다.

`classical` 조대화는 다음과 같습니다.

```cpp
#include <amgcl/coarsening/classical.hpp>

typedef amgcl::make_solver<
    amgcl::amg<
        PBackend,
        amgcl::coarsening::classical,
        amgcl::relaxation::spai0
        >,
    amgcl::solver::cg<SBackend>
    > Solver;

void setup(Solver::params &prm) {
    prm.precond.coarsening.max_elements = 2;
}
```

```
solver.type=cg
precond.coarsening.type=classical
precond.coarsening.max_elements=2
precond.relax.type=spai0
```

유한요소용 Chebyshev 완화는 다음과 같습니다.

```cpp
#include <amgcl/relaxation/chebyshev.hpp>

typedef amgcl::make_solver<
    amgcl::amg<
        PBackend,
        amgcl::coarsening::smoothed_aggregation,
        amgcl::relaxation::chebyshev
        >,
    amgcl::solver::cg<SBackend>
    > Solver;

void setup(Solver::params &prm) {
    prm.precond.coarsening.aggr.eps_signed = 0.32f;
    prm.precond.relax.degree  = 2;
    prm.precond.relax.optimal = true;
    prm.precond.relax.l1      = true;
}
```

```
solver.type=cg
precond.coarsening.type=smoothed_aggregation
precond.coarsening.aggr.eps_signed=0.32
precond.relax.type=chebyshev
precond.relax.degree=2
precond.relax.optimal=true
precond.relax.l1=true
```

강하게 늘어난 격자에서는 ILU0를 `builtin_sell_bf16`과 함께 쓰지 마십시오. [주의사항](#주의사항)을 참고하십시오.

### 3. 선형 탄성

Smoothed aggregation에는 강체 모드가 필요하며, 절점 좌표에서 계산합니다. 미지수는 절점 순서로,
첫 절점의 x, y, z 다음에 둘째 절점의 x, y, z가 오도록 놓습니다. `coords`도 같은 순서입니다.

```cpp
#include <amgcl/coarsening/rigid_body_modes.hpp>
#include <amgcl/relaxation/ilu0.hpp>

typedef amgcl::make_solver<
    amgcl::amg<
        amgcl::backend::builtin<float>,
        amgcl::coarsening::smoothed_aggregation,
        amgcl::relaxation::ilu0
        >,
    amgcl::solver::cg<SBackend>
    > Solver;

std::vector<double> coords; // x, y, z for each of the nodes

void setup(Solver::params &prm) {
    auto &c = prm.precond.coarsening;
    c.aggr.eps_strong = 0;
    c.aggr.block_size = 3;
    c.nullspace.cols  = amgcl::coarsening::rigid_body_modes(3, coords, c.nullspace.B);
}
```

실행 시 설정에서는 같은 함수로 구한 모드 `B`를 넘깁니다.

```cpp
std::vector<double> B;
int modes = amgcl::coarsening::rigid_body_modes(3, coords, B);

prm.put("solver.type", "cg");
prm.put("precond.relax.type", "ilu0");
prm.put("precond.coarsening.aggr.eps_strong", 0);
prm.put("precond.coarsening.aggr.block_size", 3);
prm.put("precond.coarsening.nullspace.cols", modes);
prm.put("precond.coarsening.nullspace.rows", n);
prm.put("precond.coarsening.nullspace.B", &B[0]);
```

좌표가 없으면 Chebyshev 완화를 쓰십시오.
`precond.relax.type=chebyshev`, `degree=4`, `kind=4`, `optimal=true`, `l1=true`입니다.

실행 시 매개변수의 기본 완화인 SPAI0도 여기서 수렴하지만, 반복이 ILU0의 약 네 배입니다. 기본값인
`precond.relax.l1_limit=1.9`를 그대로 두십시오. 제한을 끄면 전처리기가 CG에 필요한 양의 정부호가 아닐 수 있습니다.
감쇠가 기본값 0.72인 `damped_jacobi`도 같으므로 `precond.relax.damping=0.5`를 주십시오.

### 4. 대류와 확산

셀 Peclet 수 Pe = |u| h / D에 따라 고릅니다. u는 속도, h는 셀 크기, D는 확산 계수입니다.

| Pe와 격자 | 설정 |
|---|---|
| 약 1 이하 | 1번에서 `cg` 대신 `bicgstab` |
| 약 2 이상 | 아래의 `lair` |
| 약 10 이하, 강하게 늘어난 격자 | `smoothed_aggregation` 대신 `line_aggregation`을 쓰는 ILU0, 또는 `lair`. 둘 다 시험: Pe 10에서 선 기법이 한 경우는 19% 짧았고, 다른 경우는 비슷했음 |
| SUPG 유한요소 | `precond.coarsening.aggr.eps_strong=0`인 ILU0. 여기서 `lair`를 쓰려면 `one_point=true` 필요 |
| 셀마다 강하게 결합된 미지수가 여러 개 | 블록 값을 쓰는 ILU0. 격자가 강하게 늘어났으면 `smoothed_aggregation` 대신 `line_aggregation`: 14~19% 짧았음 |

**`lair`와 SPAI0:** 균일 격자와 사면체 격자, Pe 10 이상의 시험에서 ILU0를 쓰는 smoothed aggregation보다 26~52% 짧았습니다.

`rebuild()`는 속도에 의존하는 제한 연산자를 그대로 둡니다. 속도가 조금 변하는 동안은 이것으로 충분합니다.
반복 횟수가 늘면 새로 셋업하거나, [6번](#6-이어지는-계산)의 `adaptive_solver`에 맡기십시오.

```cpp
#include <amgcl/coarsening/lair.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/bicgstab.hpp>

typedef amgcl::make_solver<
    amgcl::amg<
        PBackend,
        amgcl::coarsening::lair,
        amgcl::relaxation::spai0
        >,
    amgcl::solver::bicgstab<SBackend>
    > Solver;

void setup(Solver::params &prm) {
    prm.precond.coarsening.drop_r    = 0.05f;
    prm.precond.coarsening.drop_a    = 0.01f;
    prm.precond.coarsening.one_point = true;
    prm.precond.coarse_enough        = 500;
}
```

```
solver.type=bicgstab
precond.coarsening.type=lair
precond.coarsening.drop_r=0.05
precond.coarsening.drop_a=0.01
precond.coarsening.one_point=true
precond.coarse_enough=500
precond.relax.type=spai0
```

**Smoothed aggregation과 ILU0:** 전처리기 백엔드가 `builtin_sell_bf16`이 아닌 점에 주의하십시오.

```cpp
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/bicgstab.hpp>

typedef amgcl::make_solver<
    amgcl::amg<
        amgcl::backend::builtin_sell<float>,
        amgcl::coarsening::smoothed_aggregation,
        amgcl::relaxation::ilu0
        >,
    amgcl::solver::bicgstab<SBackend>
    > Solver;

void setup(Solver::params &prm) {
    prm.precond.npre = 0;
    // prm.precond.coarsening.aggr.eps_strong = 0; // finite elements with SUPG
}
```

```
solver.type=bicgstab
precond.coarsening.type=smoothed_aggregation
precond.relax.type=ilu0
precond.npre=0
```

**블록 값:** 셀마다 미지수가 여러 개이고 블록이 꽉 찬 계에 씁니다. 인공 압축성 해석의 압력과 세 속도 성분이 한 예입니다.
미지수는 셀 순서로 놓습니다. 시간 간격이 작으면(CFL 10 이하) 단일 레벨 ILU0나 SPAI0로 충분합니다.

```cpp
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/block_matrix.hpp>
#include <amgcl/make_block_solver.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/bicgstab.hpp>

typedef amgcl::static_matrix<double, 4, 4> block;
typedef amgcl::static_matrix<float,  4, 4> block_float;

typedef amgcl::backend::builtin_sell<block>       SBackend;
typedef amgcl::backend::builtin_sell<block_float> PBackend;

typedef amgcl::make_block_solver<
    amgcl::amg<
        PBackend,
        amgcl::coarsening::smoothed_aggregation,
        amgcl::relaxation::ilu0
        >,
    amgcl::solver::bicgstab<SBackend>
    > Solver;

prm.precond.npre = 0;

Solver solve(A, prm);
amgcl::backend::builtin<block>::matrix Ab(amgcl::adapter::block_matrix<block>(A));
SBackend::matrix As(Ab);
std::tie(iters, error) = solve(As, rhs, x);
```

### 5. 여러 우변

분리형 해석에서 속도 성분별 방정식은 행렬이 같습니다. 셋업은 한 번만 하고 모든 성분에 쓰십시오.
[4번](#4-대류와-확산)의 `lair` 설정이나 1번 설정이면 이것으로 충분합니다. 하나씩 푸는 쪽이 한 번에 푸는 것과 비슷하거나 더 빨랐습니다.

ILU0를 쓸 때는 한 번에 푸십시오. ILU0로 하나씩 풀 때보다 우변 3~4개에서는 약 2배, 8개에서는 약 3배 빠릅니다.

```cpp
#include <amgcl/backend/builtin_multi.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/multi_bicgstab.hpp>

const int K = 3; // Number of the right-hand sides

typedef amgcl::backend::builtin_multi<double, K, int> SBackend;
typedef amgcl::backend::builtin_multi<float,  K, int> PBackend;

typedef amgcl::make_solver<
    amgcl::amg<
        PBackend,
        amgcl::coarsening::smoothed_aggregation,
        amgcl::relaxation::ilu0
        >,
    amgcl::solver::multi_bicgstab<SBackend>
    > Solver;

Solver solve(A);
SBackend::matrix As(A);

// f[i](k) is the element i of the right-hand side k.
std::vector<amgcl::static_matrix<double, 1, K>> f(n), x(n);

std::tie(iters, error) = solve(As, f, x); // error is the largest one
```

대칭 행렬에는 `multi_cg`를 쓰십시오. 자세한 내용은 [docs/components/multi_rhs.rst](docs/components/multi_rhs.rst)에 있습니다.

### 6. 이어지는 계산

시간 전진과 비선형 반복에서는 서로 독립적인 세 가지 방법으로 시간을 줄일 수 있습니다.
이 문서의 어느 솔버와도 함께 쓸 수 있습니다.

**더 나은 초기값:** 이전 해들로 만듭니다. 해가 시간에 따라 매끄럽게 변할 때 효과가 있습니다.

**새 셋업 대신 재구성:** 행렬의 값만 바뀌고 0이 아닌 원소의 위치가 같을 때 씁니다. 전달 연산자를 다시 씁니다.

```cpp
#include <amgcl/initial_guess.hpp>

prm.precond.allow_rebuild = true;
Solver solve(A, prm);

amgcl::initial_guess<SBackend> guess(n);
std::shared_ptr<SBackend::matrix> As;

for(int step = 0; step < nsteps; ++step) {
    // Update the values of A and f here.
    amgcl::backend::update_matrix<SBackend>(As, A);
    if (step > 0) solve.precond().rebuild(A);

    guess(*As, f, x);                           // sets x
    std::tie(iters, error) = solve(*As, f, x);
    guess.update(x);                            // remembers x
}
```

`update_matrix`는 값만 바뀐 `builtin_sell` 행렬을 새로 복사하지 않고 그 자리에서 고칩니다. CUDA와 HIP 백엔드에서는 `bprm.reuse_pattern = true`일 때 그렇게 합니다. 다른 백엔드에서는 새로 복사합니다.

행렬이 바뀌지 않았으면 재구성하지 마십시오. 초기 단계처럼 행렬이 크게 바뀐 뒤에는 새 셋업이 반복을 줄입니다.

**자동 선택:** 유지, 재구성, 새 셋업 중 하나를 측정한 시간으로 고릅니다. 초기값도 함께 만들어 줍니다.
시간 전진 계산에는 이 방법을 먼저 써 보십시오.

```cpp
#include <amgcl/adaptive_solver.hpp>

amgcl::adaptive_solver<Solver>::params prm;
prm.solver.precond.allow_rebuild = true;
prm.solver.precond.coarse_enough = 1000;
prm.guess.M = 4;                                // number of the previous solutions to use
prm.guess.symmetric = true;                     // only for symmetric positive definite matrices
amgcl::adaptive_solver<Solver> solve(prm);

for(int step = 0; step < nsteps; ++step) {
    // Update the values of A and f here.
    std::tie(iters, error) = solve(A, f, x);    // the initial x is only used in the first step
}
```

재구성을 자주 할 때는 기본값 3000 대신 `coarse_enough=1000`을 쓰십시오. 가장 거친 행렬의 직접 분해가 짧아집니다.
40만 행 이하에서 스텝당 시간이 최대 절반으로 줄었고, 그보다 큰 문제에서는 차이가 없었습니다.

재구성만 계속하면 전달 연산자가 오래되어 수렴하지 않을 수 있습니다. 대류가 강하고 `lair`를 쓸 때 그런 예가 있었습니다.
`adaptive_solver`는 이때 새로 셋업하고 풀이를 이어 갑니다.

**뉴턴 반복:** 선형계의 허용 오차를 비선형 잔차가 줄어드는 정도에 맞춥니다. 뉴턴 반복 횟수를 늘리지 않으면서
선형 반복을 줄입니다.

```cpp
#include <amgcl/forcing_term.hpp>

amgcl::forcing_term eta;                        // a new one in each time step
for(int k = 0; k < 50; ++k) {
    // Find the residual F and the Jacobian J here.
    if (norm(F) <= target) break;

    solve.tolerance(eta(norm(F), target));      // solve is an amgcl::adaptive_solver
    std::fill(dx.begin(), dx.end(), 0.0);
    solve(J, F, dx);
    // Update the solution here.
}
```

이때는 `guess.M`을 기본값 0으로 두십시오. 수정량은 이전 수정량과 비슷하지 않습니다.

`amgcl::online_solver`는 여러 설정 전체를 두고 고릅니다. 계산 중에 가장 좋은 설정이 바뀔 때 이득이 있고,
한 설정이 계속 가장 좋으면 10~20% 손해입니다. [examples/online_solver.cpp](examples/online_solver.cpp)를 참고하십시오.

### 7. 결합계

| 문제 | 전처리기 |
|---|---|
| 압축성 유동, 또는 시간 간격이 작거나 보통인 유동 | 아래 설정의 `schur_pressure_correction`. 기본값은 3~6배 오래 걸림 |
| 정상 비압축성 유동, 또는 시간 간격이 매우 큼. 압력 블록이 비어 있어도 됨 | `pressure_transform` |
| 다공성 매질의 다상 유동 | `cpr_drs` |
| 위와 같고 열전도가 강함 | `cptr`. 온도가 주로 대류로 전달되면 발산하므로 쓰지 않음 |
| 대각에 0이 있고 압력 미지수를 구분할 수 없거나, 다른 방법이 모두 수렴하지 않음 | `multilevel_ilu` |

`multilevel_ilu`를 뺀 나머지는 모두 MPI판이 있습니다.

**Schur 압력 보정:** `pmask`는 압력 미지수에서 0이 아닌 값이며, 순서는 상관없습니다. 나머지 미지수는 모두 속도 블록에 들어갑니다.

```cpp
#include <amgcl/preconditioner/schur_pressure_correction.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/solver/preonly.hpp>

typedef amgcl::backend::builtin<double> Backend;

typedef amgcl::make_solver<
    amgcl::preconditioner::schur_pressure_correction<
        amgcl::make_solver< // velocity
            amgcl::relaxation::as_preconditioner<Backend, amgcl::relaxation::ilu0>,
            amgcl::solver::preonly<Backend>
            >,
        amgcl::make_solver< // pressure
            amgcl::amg<
                Backend,
                amgcl::coarsening::smoothed_aggregation,
                amgcl::relaxation::spai0
                >,
            amgcl::solver::preonly<Backend>
            >
        >,
    amgcl::solver::bicgstab<Backend>
    > Solver;

std::vector<char> pmask;

void setup(Solver::params &prm) {
    prm.precond.pmask        = pmask;
    prm.precond.type         = 2;
    prm.precond.adjust_p     = 2;
    prm.precond.approx_schur = true;
    prm.precond.simplec_dia  = false;
}
```

```
precond.type=2
precond.adjust_p=2
precond.approx_schur=true
precond.simplec_dia=false
precond.usolver.solver.type=preonly
precond.usolver.precond.class=relaxation
precond.usolver.precond.type=ilu0
precond.psolver.solver.type=preonly
solver.type=bicgstab
```

[examples/schur_pressure_correction.cpp](examples/schur_pressure_correction.cpp)로 실제 행렬에 이 설정을 시험할 수 있습니다.
옵션 `-m '%0:4'`는 첫 미지수부터 네 개마다 하나를 압력으로 지정합니다.

두 내부 풀이의 백엔드를 단정밀도 `amgcl::backend::builtin<float>`로 바꾸면 풀이 시간이 약 10% 줄어듭니다. 바깥 풀이는 `builtin<double>`을 그대로 쓰고, `solve(A, rhs, x)`처럼 원래 행렬을 넘겨야 합니다. 넘기지 않으면 반올림된 전처리기 행렬로 풉니다.

**속도와 압력을 하나의 AMG로 풀기:** `kind`로 속도 성분과 압력을 구분해, 거친 레벨에서 서로 섞이지 않게 합니다.

```cpp
#include <amgcl/preconditioner/pressure_transform.hpp>
#include <amgcl/coarsening/unknown_based.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/fgmres.hpp>

typedef amgcl::backend::builtin<double> Backend;

typedef amgcl::make_solver<
    amgcl::preconditioner::pressure_transform<
        amgcl::amg<
            Backend,
            amgcl::coarsening::unknown_based<
                amgcl::coarsening::smoothed_aggregation
                >::type,
            amgcl::relaxation::ilu0
            >
        >,
    amgcl::solver::fgmres<Backend>
    > Solver;

std::vector<char> pmask; // not zero for the pressure
std::vector<int>  kind;  // 0, 1, 2 for the velocity components, 3 for the pressure

void setup(Solver::params &prm) {
    prm.precond.pmask = pmask;
    prm.precond.precond.coarsening.kind = kind;
}
```

Taylor-Hood 요소에서는 ILU0가 실패하므로 SPAI0를 쓰십시오. 유한체적에서는 반대입니다.

**다공성 매질:** 미지수는 셀 순서로 놓고 압력이 첫째입니다. `cptr`에서는 온도가 둘째입니다.

```cpp
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/block_matrix.hpp>
#include <amgcl/preconditioner/cpr_drs.hpp>
#include <amgcl/preconditioner/cptr.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/bicgstab.hpp>

typedef amgcl::static_matrix<double, 3, 3> block; // p, T, s
typedef amgcl::static_matrix<double, 3, 1> block_rhs;

typedef amgcl::backend::builtin<block>  Backend;
typedef amgcl::backend::builtin<double> PressureBackend;
typedef amgcl::backend::builtin<amgcl::static_matrix<double, 2, 2>> ThermalBackend;

typedef amgcl::relaxation::as_preconditioner<Backend, amgcl::relaxation::ilu0> Global;

typedef amgcl::make_solver<
    amgcl::preconditioner::cpr_drs<
        amgcl::amg<
            PressureBackend,
            amgcl::coarsening::smoothed_aggregation,
            amgcl::relaxation::spai0
            >,
        Global
        >,
    amgcl::solver::bicgstab<Backend>
    > CPR;

// With strong heat conduction:
typedef amgcl::make_solver<
    amgcl::preconditioner::cptr<
        amgcl::amg<
            ThermalBackend,
            amgcl::coarsening::smoothed_aggregation,
            amgcl::relaxation::ilu0
            >,
        Global
        >,
    amgcl::solver::bicgstab<Backend>
    > CPTR;

CPR solve(amgcl::adapter::block_matrix<block>(A));

auto f = reinterpret_cast<const block_rhs*>(rhs.data());
auto y = reinterpret_cast<block_rhs*>(x.data());

std::tie(iters, error) = solve(
    amgcl::make_iterator_range(f, f + n / 3),
    amgcl::make_iterator_range(y, y + n / 3));
```

**마지막 수단:** 다단 ILU는 미지수의 종류를 몰라도 쓸 수 있습니다. 대부분 직렬이고 일반 유한체적 행렬에서는 ILU0보다
6~15배 오래 걸리므로, 다른 방법을 먼저 시험하십시오. 작은 문제나 2차원 문제에서는 직접 해법이 더 빠를 수 있습니다.

```cpp
#include <amgcl/preconditioner/multilevel_ilu.hpp>
#include <amgcl/solver/fgmres.hpp>

typedef amgcl::backend::builtin<double> Backend;

typedef amgcl::make_solver<
    amgcl::preconditioner::multilevel_ilu<Backend>,
    amgcl::solver::fgmres<Backend>
    > Solver;

void setup(Solver::params &prm) {
    prm.solver.M = 60;
    // prm.precond.fill = 10; // when the convergence is slow, 5 by default
}
```

### 8. MPI

설정은 같고 `amgcl/mpi`의 클래스를 씁니다. 전체 프로그램은
[튜토리얼](docs/tutorial/poisson3DbMPI.rst)에 있으며, `examples/mpi/mpi_solver.cpp`로 설정을 시험할 수 있습니다.

| 경우 | 변경 |
|---|---|
| 대류 문제의 ILU0, 프로세스 2개 이상 | `precond.coarsening.aggr.mis2=true` |
| 강한 대류의 `lair` | 없음 |
| 프로세스가 많거나, 셋업 한 번으로 여러 번 풀기 | ILU0 대신 `precond.relax.type=fsai`. 반복 횟수가 프로세스 수에 거의 영향받지 않음 |
| 프로세스가 아주 많아 전역 축약이 시간의 큰 부분을 차지 | `solver.type=sketched_gmres`, `solver.s_step=5`. 반복 다섯 번에 축약 한 번. 64프로세스 모사에서만 이득을 확인 |
| 확산 | 없음. `aggr.parallel`은 쓸 수 없음 |
| `mpi::schur_pressure_correction` | 없음. [7번](#7-결합계)의 설정을 그대로 씀. `pmask`는 각 프로세스의 미지수를 나타냄 |
| `mpi::pressure_transform`과 `mpi::coarsening::unknown_based` | `precond.precond.coarsening.aggr.mis2=true`, `precond.precond.repart.min_per_proc=2000`. `pmask`와 `kind`는 각 프로세스의 미지수를 나타냄 |
| `mpi::cptr` | 없음. 한 셀의 미지수는 모두 같은 프로세스에 있어야 함 |

프로세스 안에서 OpenMP 스레드도 쓸 때는 코어 묶기를 확인하십시오. Open MPI는 기본으로 프로세스를 코어 하나에
묶는 경우가 있고, 그러면 그 프로세스의 스레드가 모두 한 코어를 나눠 씁니다. 4코어에서 프로세스 1개, 스레드 4개로
잰 전체 시간이 기본 묶기에서는 3.1초, 아래처럼 실행하면 0.86초였습니다(96^3, 대류).

```
OMP_NUM_THREADS=4 OMP_PLACES=cores OMP_PROC_BIND=close mpirun --map-by slot:PE=4 --bind-to core -np 2 ./solver
```

`PE`는 프로세스당 코어 수이며 `OMP_NUM_THREADS`와 같게 둡니다.

### 9. GPU

> 이 옵션들은 모의 GPU에서만 확인했습니다. 실제 GPU에서의 속도는 알 수 없습니다.
> 측정 명령은 [examples/gpu_options.md](examples/gpu_options.md), 자세한 설명은
> [GPU_EXPERIMENT.md](GPU_EXPERIMENT.md)에 있습니다.

| 줄이려는 것 | 쓸 것 |
|---|---|
| 커널마다 장치를 기다리는 시간 | 매크로 `AMGCL_GPU_ASYNC_OPS`, `AMGCL_GPU_FUSED_OPS`, `AMGCL_GPU_CACHE_DESCRIPTORS` |
| 전처리기 행렬의 크기 | 백엔드 `device_sell<cuda<float>, device_bfloat16>` |
| ILU0의 순차적인 삼각 풀이 | `relaxation::multicolor_dilu`, 컴파일 시 선택. 강한 대류에서는 ILU0보다 반복이 약 2배 |
| 가장 거친 레벨의 전송 | 백엔드 `cuda<double, solver::device_dense<double>>`. 반복이 늘 수 있음 |
| ILU0의 `rebuild()`에서 반복되는 분석 | `precond.relax.reuse_analysis=true`, CUDA 12.1 이상 |
| 값만 바뀔 때 `rebuild()`의 전송과 메모리 할당 | 백엔드 매개변수에서 `bprm.reuse_pattern = true` |

결합계의 전처리기([7번](#7-결합계))도 이 백엔드에서 쓸 수 있습니다. 행렬을 나누는 일은 CPU가 합니다.

## 주의사항

| 상황 | 증상 | 대처 |
|---|---|---|
| 강하게 늘어난 격자에서 ILU0 또는 `line` 완화와 `builtin_sell_bf16` | 반복이 크게 늘거나 수렴하지 않음 | 전처리기에 `builtin_sell<float>`나 `builtin<float>` 사용 |
| `precond.cycle.type=krylov`와 `bicgstabl` | 수렴했다고 보고하지만 해가 틀림 | `fgmres`를 쓰거나, 대칭 행렬이면 `cg`와 `solver.flexible=true` 사용. `solver.verify=true`는 참 잔차를 돌려주고 이어서 풀어 보지만, 더 오래 걸리고 허용 오차에 도달하기 전에 멈출 수 있으므로 반환값 확인 |
| `precond.cycle.type=krylov`와 `cg` | 반복이 필요 이상으로 많음 | `solver.flexible=true` |
| `cg`와 비대칭 완화. 예: `npre=0`인 Gauss-Seidel | 수렴이 느리거나 수렴하지 않음 | `solver.flexible=true` |
| 행렬의 값을 그 자리에서 바꿈 | 완화가 자체 사본을 가지고 있어 이전 값을 계속 씀 | `solve.precond().rebuild(A)` 호출 |
| `builtin_sell` 백엔드나 MPI에서 `rebuild()` | 예외: `allow_rebuild is not set` | 셋업 전에 `precond.allow_rebuild=true` |
| `builtin_sell_bf16`에서 `solve(f, x)` | 전처리기의 행렬이 반올림되어 있어 컴파일되지 않음 | 행렬을 넘김: `solve(As, f, x)` |
| 탄성 문제에서 `cg`와 감쇠가 기본값인 `damped_jacobi`, 또는 `precond.relax.l1_limit=0`인 SPAI0 | 반복이 수백 번이거나 수렴하지 않음 | [3번](#3-선형-탄성)의 ILU0나 Chebyshev 사용. 아니면 `damped_jacobi`에 `precond.relax.damping=0.5`를 주고, SPAI0는 기본 제한을 유지 |
| 납작한 육면체 유한요소에 `precond.relax.l1_limit=0`인 SPAI0 | 수렴하지 않음 | 기본 제한을 유지하거나 [2번](#2-늘어난-격자와-계수-급변)의 Chebyshev 사용 |
| 비정렬 격자의 셀 번호가 무작위에 가까움 | 행렬 곱과 ILU0가 필요 이상으로 느림 | 격자마다 한 번 `amgcl::adapter::reorder`나 격자 생성기로 번호를 다시 매김. 사면체 시험에서 시간이 약 20% 줄었음 |
| 확산 문제에 `lair` | 느리거나 수렴하지 않음 | smoothed aggregation 사용 |
| SUPG 유한요소에 `one_point=false`인 `lair` | 느리거나 수렴하지 않음 | `one_point=true`로 바꾸거나 [4번](#4-대류와-확산)의 ILU0 사용 |
| 속도가 크게 바뀐 뒤 `lair`에 `rebuild()` | 제한 연산자가 이전 것이므로 반복이 빠르게 늘어남 | 새로 셋업하거나 `adaptive_solver` 사용 |
| 전처리기를 `rebuild()` 없이 여러 시간 단계에 계속 씀 | 계수가 크게 바뀌면 수렴하지 않음 | `rebuild()`를 호출하거나 `adaptive_solver` 사용 |
| 대류 문제에서 SPAI0와 거친 레벨의 추가 완화(`npre=1,2`) | BiCGStab이 발산할 수 있음 | 완화를 한 번으로 유지 |
| 확산 문제에 `aggr.mis2=true` | 반복이 늘어남 | 끈 상태로 유지 |
| 강하게 늘어난 격자에 `aggr.parallel=true` | 반복이 늘어남 | 끈 상태로 유지하거나 `line_aggregation` 사용 |
| 늘어난 격자에서 `line_aggregation`과 SPAI0 | 반복이 크게 늘어남 | `line`이나 ILU0 완화 사용 |
| MPI에서 ILU0 | 프로세스가 많아질수록 반복이 늘어남 | [8번](#8-mpi) 참고 |
| GPU 옵션 | 실제 GPU에서 시간을 재지 않음 | 먼저 측정. [9번](#9-gpu) 참고 |

5점, 7점 격자에서 ILU0는 잔차를 첫 삼각 풀이와 함께 계산해 더 빠릅니다. `builtin` 백엔드와 스레드 2개 이상에서
작동하며, `builtin_sell`이나 MPI에서는 작동하지 않습니다. 벡터화된 삼각 풀이는 모두에서 작동합니다.

### 수렴하지 않을 때

1. 크기를 확인하십시오. `std::cout << solve.precond()`가 레벨을 출력합니다. 미지수가 많은 레벨 하나뿐이거나
   크기가 아주 천천히 줄면 조대화가 행렬에 맞지 않는 것입니다.
2. SPAI0를 ILU0로, `builtin_sell_bf16`을 `builtin_sell<float>`로 바꾸십시오.
3. 전처리기 백엔드를 `builtin<double>`로 바꾸십시오.
4. BiCGStab을 `sketched_gmres`, `solver.M=100`으로 바꾸십시오. GPU에서는 `fgmres`, `solver.M=60`을 쓰십시오.
5. `solver.verify=true`로 참 잔차를 확인하십시오.
6. [7번](#7-결합계)의 `multilevel_ilu`나 직접 해법을 시험하십시오.

## 추가된 옵션

모두 끄면 이전 결과가 그대로 나옵니다. 기본값은 builtin 백엔드를 쓰는 `amgcl::amg` 기준입니다.

### 자동 적용

| 항목 | 설명 |
|---|---|
| `precond.coarsening.aggr.symmetrize`, `true` | 비대칭 행렬을 위한 집합화. 대류 문제에서 훨씬 빠름. `false`면 이전 동작. SPAI0를 쓰는 SUPG 요소에서는 느려질 수 있음 |
| 메모리를 덜 쓰는 셋업 | [examples/setup_memory.md](examples/setup_memory.md) |
| SELL 행렬의 대각선 저장 | [examples/sell_diagonals.md](examples/sell_diagonals.md) |
| 벡터화된 ILU 삼각 풀이 | 스레드 2개 이상 |
| 분산 GMRES, FGMRES, LGMRES의 블록 직교화 | OpenMP에서는 `solver.cgs2=true` 설정 |

### 백엔드

| 백엔드 | 용도 | 도움이 될 때 | 도움이 안 될 때 |
|---|---|---|---|
| `builtin_sell<T>` | 벡터화된 행렬 곱 | SPAI0, Jacobi, Chebyshev | 셋업당 반복이 적을 때. 행렬을 복사하기 때문 |
| `builtin_sell_bf16<float>` | 위와 같고 값이 16비트. 전처리기 전용 | SPAI0. smoothed aggregation과 `lair` 모두 | 늘어난 격자의 ILU0와 `line` |
| `builtin_multi<T, K>` | 우변 `K`개를 한 번에 풀이 | ILU0 | 우변이 8개 미만인 SPAI0 |

### 조대화, `precond.coarsening`

| 옵션 | 기본값 | 용도 | 도움이 될 때 | 도움이 안 될 때 |
|---|---|---|---|---|
| `aggr.eps_signed` | 0(꺼짐), 0.32 권장 | 고전 AMG처럼 부호로 강한 연결 판정 | 납작한 육면체 요소 | 사면체 |
| `aggr.mis2` | false | 더 큰 집합체 | MPI에서 대류 문제의 ILU0 | 확산, 탄성 |
| `aggr.parallel` | false | 병렬 집합화. MPI 없음 | 확산 문제의 셋업 | 강하게 늘어난 격자, 작은 행렬 |
| `distributed_lumping` | false | smoothed aggregation에서 대각의 부호 유지 | 안전장치. 결과가 바뀌는 일은 드묾 | |
| `type=line_aggregation` | | 강한 연결의 선을 따라 조대화하는 smoothed aggregation | 강하게 늘어난 격자. `line`이나 ILU0 완화와 함께 | 균일 격자. 달라지는 것이 없음. MPI에서 대류 |
| `type=classical` | | 거리 2 보간을 쓰는 고전 AMG. 스칼라 값 전용, MPI 없음 | 늘어난 격자와 계수 급변이 함께 있을 때 | 단순 확산 |
| `aggressive_levels` | 0 | `classical`의 계층 크기 축소 | 메모리 절약, 일부 늘어난 격자 | |
| `type=lair` | | 대류용 축소 기반 AMG | Pe 약 2 이상, [4번](#4-대류와-확산) 참고 | 확산 |
| `one_point` | false | `lair`에서 더 저렴한 보간 | 대류, SUPG 포함 | 확산 |
| `drop_r`, `drop_a` | 0, 0.05와 0.01 권장 | `lair`에서 작은 원소 제거 | 대류 | 더 큰 값 |
| `dominance` | 0, 0.1 권장 | `lair`의 제한 연산자 개선 | 사면체 격자의 강한 대류 | 정렬 격자 |
| `type=quality_aggregation` | | K-cycle용 집합화 | 대류가 강한 큰 격자 | 확산 |

### 순환, `precond`

| 옵션 | 기본값 | 용도 | 도움이 될 때 | 도움이 안 될 때 |
|---|---|---|---|---|
| `cycle.type` | standard | `krylov`(K-cycle) 또는 `kappa` | 격자가 커져도 반복이 덜 늘어남 | 작은 문제. 솔버는 주의사항 참고 |
| `npre`, `npost` | 1 | `npre=0`은 완화를 한 번 줄임. 목록도 가능: `1,2,4`는 첫째, 둘째, 나머지 레벨의 횟수 | `npre=0`: ILU0와 BiCGStab. 목록: 배정밀도 SPAI0와 늘어난 격자 | 목록: 대류, `builtin_sell_bf16` |
| `coarse_enough` | 미지수 3000개, 500 권장 | 직접 푸는 레벨의 크기 | `lair`의 셋업, 3~30% 단축 | |

### 완화, `precond.relax`

| 옵션 | 기본값 | 용도 | 도움이 될 때 | 도움이 안 될 때 |
|---|---|---|---|---|
| `l1_limit` | 1.9, 블록 값은 0(꺼짐) | 대칭 양의 정부호 행렬이면 SPAI0가 항상 수렴하도록 함. 필요한 행만 바꿈. 0이면 이전 동작 | 납작한 육면체 요소, 탄성 | 유한체적: 반복 수가 같음. 블록 값: 반복이 늘어남 |
| `optimal`, `l1` | false | 개선된 Chebyshev 다항식. `degree=2`와 함께 둘 다 사용 | 늘어난 격자, 계수 급변, 탄성(`degree=4`, `kind=4`) | 대류 |
| `type=line` | | 강한 연결의 선을 따라 직접 풀이 | 강하게 늘어난 격자. `line_aggregation`과 함께 | 대류. ILU0가 더 빠름 |
| `block_rows` | 0(꺼짐), 1024 권장 | 행렬을 한 번만 읽는 Chebyshev | 큰 2차원 문제, 스레드 1개 | 캐시에 들어가는 행렬 |
| `type=fsai` | | 행렬 곱만 쓰는 근사 역행렬 | 많은 프로세스, 셋업 한 번으로 여러 번 풀기 | 한 번만 풀 때. 셋업이 더 김 |
| `solve.balanced` | false | ILU 삼각 풀이의 장벽 수 감소 | 셋업 한 번으로 여러 번 풀기 | 한 번만 풀 때 |
| `type=fc_jacobi` | | `lair`용 완화. `precond.npre=0` 설정 | 시험에서 SPAI0보다 빠르지 않았음 | 다른 조대화 |

### 결합계 전처리기

| 클래스 | 용도 | 참고 |
|---|---|---|
| `preconditioner::pressure_transform`, `coarsening::unknown_based` | 속도와 압력을 하나의 AMG로 풀이 | [7번](#7-결합계) |
| `preconditioner::cptr` | 타원형 미지수가 둘 이상인 CPR | [7번](#7-결합계) |
| `preconditioner::multilevel_ilu` | 대각에 0이 있는 행렬 | [7번](#7-결합계) |
| `cpr`, `cpr_drs`, `cptr`, `schur_pressure_correction`의 `rebuild()` | 같은 구조에 새 값 적용. MPI에서는 내부 AMG에 `allow_rebuild=true` 설정 | [6번](#6-이어지는-계산) |
| `cpr`, `cpr_drs`의 `pressure_residual=true` | 전체 행렬 곱을 압력 식만의 곱으로 대체. 셀당 미지수 3~4개에서 반복당 시간 4~16% 감소, 메모리 증가. MPI에서는 지원하지 않음 | [7번](#7-결합계) |

### 솔버

| 옵션 | 기본값 | 용도 | 도움이 될 때 | 도움이 안 될 때 |
|---|---|---|---|---|
| `solver.verify` | false | 참 잔차를 돌려주고, 너무 크면 이어서 풀이. 실행 시 설정 또는 `solver::verified_solver<Solver>` | 결과가 의심스러울 때 | |
| `solver.type=sketched_gmres` | | FGMRES와 반복 횟수가 거의 같으면서 직교화 비용과 메모리가 적은 해법. 반복당 전역 축약 1회 | `fgmres`나 `gmres`를 쓰던 곳. OpenMP와 MPI | GPU 백엔드(예외 발생). BiCGStab이 잘 수렴하면 시간은 비슷하고 메모리는 더 씀 |
| `solver.flexible` | false | 전처리기가 바뀌거나 비대칭인 CG | K-cycle, 한쪽만 하는 완화 | 대칭 전처리기 |
| `solver.energy_norm` | false | 에너지 노름 오차의 추정치로 CG 종료 | 유한요소 | |
| `amgcl::initial_guess` | | 이전 해들로 초기값 계산 | 매끄러운 시간 전진 | 불규칙한 변화 |
| `amgcl::adaptive_solver` | | 셋업 시점 선택 | 천천히 바뀌는 행렬 | 매번 크게 바뀔 때 |
| `amgcl::online_solver` | | 설정 선택 | 바뀌는 문제 | 가장 좋은 설정을 이미 알 때 |

실수 대칭 압력 문제용 옵션(`solver/pressure.hpp`, `solver/pressure_tuner.hpp`)은
[examples/pressure_auto.md](examples/pressure_auto.md)와 [examples/pressure_tuner.md](examples/pressure_tuner.md),
MPI 통신 옵션은 [examples/mpi_transport.md](examples/mpi_transport.md)와
[examples/mpi_pipeline.md](examples/mpi_pipeline.md)에 있습니다. 측정값은
[examples/optimization_benchmarks.md](examples/optimization_benchmarks.md)와
[examples/optimization_progress.md](examples/optimization_progress.md)를 참고하십시오.
