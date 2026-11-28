# -*- coding: utf-8 -*-
"""统一 LP 内核 M(theta)

    min  sum_t  pi_t * B_t
    s.t. B_t + D_t + G_t >= L_t + C_t          (母线功率平衡，右端含 C，>= 即隐含弃光)
         0 <= B_t,  0 <= C_t <= cmax,  0 <= D_t <= cmax
         e_t = e_{t-1} + eta*C_t - D_t/eta,   e_0 给定,  e_t in [emin, emax]

EMSx experiments supply each site's parameters explicitly.
All flows are energy per 15-minute interval (kWh).
With USE_LEX=True, linprog below performs charge minimization followed by
throughput minimization within the primary-cost budget LEX_TOL.
"""
import numpy as np
from scipy.optimize import linprog as _linprog
from scipy import sparse

DT = 0.25
ETA = 0.95
E_MIN, E_MAX = 30.0, 270.0
P_MAX = 75.0
C_MAX = P_MAX * DT          # Site-1 defaults; study.py overrides per site.


def solve_lp(pi, L, G, e0, eT=None, eta=ETA, emin=E_MIN, emax=E_MAX,
             cmax=C_MAX, ub_buy=None, plan_eps=0.0):
    """单层 LP。eT=None 表示日末储电量自由。返回 (B, C, D, E, cost)。"""
    pi = np.asarray(pi, float); L = np.asarray(L, float); G = np.asarray(G, float)
    T = len(pi)
    n = 4 * T
    iB, iC, iD, iE = 0, T, 2 * T, 3 * T

    c = np.zeros(n); c[iB:iB + T] = pi; c[iC:iC + T] = plan_eps; c[iD:iD + T] = plan_eps

    lb = np.zeros(n); ub = np.full(n, np.inf)
    if ub_buy is not None:
        ub[iB:iB + T] = ub_buy
    ub[iC:iC + T] = cmax
    ub[iD:iD + T] = cmax
    lb[iE:iE + T] = emin
    ub[iE:iE + T] = emax
    if eT is not None:                       # 固定日末储电量
        lb[iE + T - 1] = eT
        ub[iE + T - 1] = eT

    # --- 行1..T: 母线平衡  -(B + D - C) <= G - L ---
    r = np.arange(T)
    A_ub = sparse.coo_matrix((
        np.concatenate([-np.ones(T), np.ones(T), -np.ones(T)]),
        (np.concatenate([r, r, r]),
         np.concatenate([iB + r, iC + r, iD + r]))), shape=(T, n)).tocsr()
    b_ub = G - L

    # --- 行T+1..2T: SOC 递推  E_t - E_{t-1} - eta*C_t + D_t/eta = b_eq ---
    rows, cols, vals, b_eq = [], [], [], np.zeros(T)
    rows += list(r); cols += list(iE + r); vals += [1.0] * T
    m = r[1:]
    rows += list(m); cols += list(iE + m - 1); vals += [-1.0] * (T - 1)
    rows += list(r); cols += list(iC + r); vals += [-eta] * T
    rows += list(r); cols += list(iD + r); vals += [1.0 / eta] * T
    b_eq[0] = e0
    A_eq = sparse.coo_matrix((vals, (rows, cols)), shape=(T, n)).tocsr()

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=list(zip(lb, ub)), method='highs')
    if res.status != 0:
        raise RuntimeError('LP 失败: %s' % res.message)
    B = res.x[iB:iB + T]; C = res.x[iC:iC + T]
    D = res.x[iD:iD + T]; E = res.x[iE:iE + T]
    return B, C, D, E, res.fun


def summarize(B, C, D, E, pi, L, G, e0, label=''):
    """打印 + 返回关键指标"""
    net = L.sum() - G.sum()
    curt = L + C - B - D - G                     # >= 0 即弃光量
    out = dict(
        购电量=B.sum(), 购电费=float(pi @ B), 充电量=C.sum(), 放电量=D.sum(),
        净负荷=net, 损耗=B.sum() - net, 弃光=curt.sum(),
        弃光段数=int((curt > 1e-6).sum()), SOCmin=E.min(), SOCmax=E.max(),
        终点=E[-1], 起点=e0, 平均电价=float(pi @ B) / B.sum() if B.sum() > 0 else 0.0)
    if label:
        print('--- %s ---' % label)
        print('  购电量 %12.2f kWh   购电费 %12.2f 元' % (out['购电量'], out['购电费']))
        print('  充电 %12.2f  放电 %12.2f  损耗 %10.2f (=0.19*充? %.2f)'
              % (out['充电量'], out['放电量'], out['损耗'], 0.19 * out['充电量']))
        print('  弃光 %12.4f kWh (%d/%d 段)   SOC %.2f~%.2f -> %.2f'
              % (out['弃光'], out['弃光段数'], len(pi), out['SOCmin'], out['SOCmax'], out['终点']))
    return out


def no_storage_cost(pi, L, G):
    """无储能基准：负净负荷段只能弃光，购电 = max(0, L-G)"""
    return float(pi @ np.maximum(L - G, 0.0))


def solve_adjust(pi, L, Gf, Bp, e0, eT=None, eta=ETA, emin=E_MIN, emax=E_MAX, cmax=C_MAX,
                 ba_floor=False, eps=1e-6, alpha=0.5, beta=1.5):
    'Adjustment LP. With USE_LEX=True, throughput weights are removed from the primary cost and replaced by an explicit second-stage minimization. ba_floor remains False in all manuscript experiments; no lower bound at the planned purchase is imposed.'
    pi = np.asarray(pi, float); L = np.asarray(L, float)
    Gf = np.asarray(Gf, float); Bp = np.asarray(Bp, float)
    T = len(pi)
    n = 6 * T
    iB, iC, iD, iE, iP, iN = 0, T, 2 * T, 3 * T, 4 * T, 5 * T

    c = np.zeros(n); c[iP:iP + T] = alpha * pi; c[iN:iN + T] = beta * pi
    c[iC:iC + T] = eps; c[iD:iD + T] = eps
    lb = np.zeros(n); ub = np.full(n, np.inf)
    ub[iC:iC + T] = cmax; ub[iD:iD + T] = cmax
    lb[iE:iE + T] = emin; ub[iE:iE + T] = emax
    if ba_floor:
        lb[iB:iB + T] = Bp
    if eT is not None:
        lb[iE + T - 1] = eT; ub[iE + T - 1] = eT

    r = np.arange(T)
    rows, cols, vals = [], [], []
    # 行 0..T-1   平衡: -Ba + C - D <= Gf - L
    rows += list(r); cols += list(iB + r); vals += [-1.0] * T
    rows += list(r); cols += list(iC + r); vals += [1.0] * T
    rows += list(r); cols += list(iD + r); vals += [-1.0] * T
    # 行 T..2T-1  p >= Bp - Ba  =>  -Ba - p <= -Bp
    rows += list(T + r); cols += list(iB + r); vals += [-1.0] * T
    rows += list(T + r); cols += list(iP + r); vals += [-1.0] * T
    # 行 2T..3T-1 n >= Ba - Bp  =>  Ba - n <= Bp
    rows += list(2 * T + r); cols += list(iB + r); vals += [1.0] * T
    rows += list(2 * T + r); cols += list(iN + r); vals += [-1.0] * T
    A_ub = sparse.coo_matrix((vals, (rows, cols)), shape=(3 * T, n)).tocsr()
    b_ub = np.concatenate([Gf - L, -Bp, Bp])

    # SOC 递推
    rows, cols, vals, b_eq = [], [], [], np.zeros(T)
    rows += list(r); cols += list(iE + r); vals += [1.0] * T
    m = r[1:]
    rows += list(m); cols += list(iE + m - 1); vals += [-1.0] * (T - 1)
    rows += list(r); cols += list(iC + r); vals += [-eta] * T
    rows += list(r); cols += list(iD + r); vals += [1.0 / eta] * T
    b_eq[0] = e0
    A_eq = sparse.coo_matrix((vals, (rows, cols)), shape=(T, n)).tocsr()

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=list(zip(lb, ub)), method='highs')
    if res.status != 0:
        raise RuntimeError('调整层 LP 失败: %s' % res.message)
    return (res.x[iB:iB + T], res.x[iC:iC + T], res.x[iD:iD + T], res.x[iE:iE + T], res.fun)


USE_LEX = True
LEX_TOL = 1e-8

def linprog(c, **kw):
    if not USE_LEX:
        return _linprog(c, **kw)
    n=len(c);blocks=6 if n%6==0 and kw['A_ub'].shape[0]==n//2 else 4
    T=n//blocks;primary=np.asarray(c,float).copy()
    primary[T:3*T]=0.0
    options=dict(primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9)
    kw=dict(kw);kw['method']='highs-ds';kw['options']=options
    first=_linprog(primary,**kw)
    if first.status!=0:return first
    optimum=float(primary@first.x)
    second=np.zeros(n);second[T:3*T]=1.0
    kk=dict(kw);kk['A_ub']=sparse.vstack([kw['A_ub'],sparse.csr_matrix(primary.reshape(1,-1))],format='csr')
    kk['b_ub']=np.r_[kw['b_ub'],optimum+LEX_TOL]
    res=_linprog(second,**kk)
    if res.status!=0:raise RuntimeError('lexicographic second stage failed: '+res.message)
    gap=float(primary@res.x)-optimum
    if gap>LEX_TOL+5e-9:raise RuntimeError('primary cost budget violated: '+str(gap))
    res.fun=float(primary@res.x);res.primary_gap=gap
    return res
