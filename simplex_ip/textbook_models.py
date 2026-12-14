"""
Builds the 11 textbook models ("L.P. Application Areas and Example Problems")
and writes each one into  problems/<nn>_<name>/  as solver input files.

Run:   python scripts/build_problems.py
"""

import os

from .model import Model

# <repo root>/problems  (this file lives in <repo root>/simplex_ip/)
OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "problems")


# ---------------------------------------------------------------------------
# 1. Production planning - product composition
# ---------------------------------------------------------------------------
def p01():
    m = Model(
        "production_composition", "1. Production Planning - Product Composition",
        "Five products use lathe, drilling and assembly time. Maximize weekly "
        "profit.\nLathe: 3 machines x 2 shifts x 8 h x 6 days = 17280 min/week.\n"
        "Drill: 2 machines x 2 shifts x 8 h x 6 days = 11520 min/week.\n"
        "Assembly: 8 workers x 8 h x 6 days = 23040 man-min/week.")
    m.add_vars(["x1", "x2", "x3", "x4", "x5"])
    m.set_objective({"x1": 55, "x2": 60, "x3": 35, "x4": 40, "x5": 20}, "max")
    m.add_constraint({"x1": 12, "x2": 20, "x4": 25, "x5": 15}, "<=", 17280, "lathe")
    m.add_constraint({"x1": 10, "x2": 8, "x3": 16}, "<=", 11520, "drill")
    m.add_constraint({v: 20 for v in ("x1", "x2", "x3", "x4", "x5")}, "<=", 23040,
                     "assembly")
    m.make_integer_variant()          # whole units
    return m


# ---------------------------------------------------------------------------
# 2. Distribution and logistics planning (transshipment network)
# ---------------------------------------------------------------------------
def p02():
    m = Model(
        "distribution_logistics", "2. Distribution and Logistic Planning",
        "Variable XY = tons of wheat shipped from city X to city Y per month.\n"
        "Codes: I=Istanbul, A=Ankara, K=Kirklareli, Z=Izmir, B=Balikesir, "
        "D=Adana, E=Erzurum.\nIstanbul must receive 7000 t and Ankara 3000 t "
        "(net inflow). Storage cities can ship out (net) at most their capacity.\n"
        "Minimize total transportation cost (TL).")
    pair_cost = {
        ("I", "A"): 500, ("I", "K"): 200, ("I", "Z"): 200, ("I", "B"): 400,
        ("I", "D"): 800, ("I", "E"): 700, ("A", "Z"): 400, ("A", "B"): 300,
        ("A", "D"): 350, ("A", "E"): 600, ("K", "Z"): 500, ("Z", "B"): 300,
        ("Z", "D"): 300, ("B", "D"): 950, ("D", "E"): 700,
    }
    arcs = {}
    for (u, v), cost in pair_cost.items():        # table is symmetric
        arcs[u + v] = cost
        arcs[v + u] = cost
    m.add_vars(list(arcs))
    m.set_objective(arcs, "min")

    def flow(node, sign):
        """sign=+1: inflow - outflow;  sign=-1: outflow - inflow."""
        coeffs = {}
        for a in arcs:
            if a[1] == node:
                coeffs[a] = coeffs.get(a, 0) + sign
            if a[0] == node:
                coeffs[a] = coeffs.get(a, 0) - sign
        return coeffs

    for node, req in (("I", 7000), ("A", 3000)):
        m.add_constraint(flow(node, +1), ">=", req, f"requirement_{node}")
    for node, cap in (("K", 2000), ("Z", 2000), ("B", 1500), ("D", 3500), ("E", 1500)):
        m.add_constraint(flow(node, -1), "<=", cap, f"capacity_{node}")
    return m


# ---------------------------------------------------------------------------
# 3. Currency exchange planning
# ---------------------------------------------------------------------------
def p03():
    m = Model(
        "currency_exchange", "3. Currency Exchange Planning",
        "Currencies: 1=Dollar, 2=Euro, 3=Yuan, 4=Peso, 5=Yen (millions).\n"
        "x_ij = amount of currency i sold to buy currency j; x_ii = cash kept "
        "in currency i at the end of the day.\nPositions: USA +2, Europe +5, "
        "China -8, Mexico +15, Japan -1280.\nMaximize the final assets valued "
        "in dollars (coefficients exactly as printed in the textbook).")
    names = [f"x{i}{j}" for i in range(1, 6) for j in range(1, 6)]
    m.add_vars(names)
    m.set_objective({"x11": 1, "x22": 1.427, "x33": 0.1236, "x44": 0.076,
                     "x55": 0.00444}, "max")
    # rate coefficient of x_ji in the balance of currency i (as printed)
    incoming = {
        1: {"x21": 1.4250, "x31": 0.12340, "x41": 0.0759, "x51": 0.00443},
        2: {"x12": 0.6998, "x32": 0.08647, "x42": 0.0532, "x52": 0.00310},
        3: {"x13": 8.0780, "x23": 11.5500, "x43": 0.6146, "x53": 0.03586},
        4: {"x14": 13.135, "x24": 18.7700, "x34": 1.6250, "x54": 0.05815},
        5: {"x15": 224.70, "x25": 320.70, "x35": 27.760, "x45": 17.102},
    }
    position = {1: 2, 2: 5, 3: -8, 4: 15, 5: -1280}
    for i in range(1, 6):
        coeffs = {f"x{i}{j}": 1.0 for j in range(1, 6)}
        for var, rate in incoming[i].items():
            coeffs[var] = -rate
        m.add_constraint(coeffs, "==", position[i], f"balance_currency_{i}")
    return m


# ---------------------------------------------------------------------------
# 4. Personnel scheduling
# ---------------------------------------------------------------------------
def p04():
    m = Model(
        "personnel_scheduling", "4. Personnel Scheduling",
        "Supermarket cashier shifts. F1: full-time 09-17, F2: full-time 13-21, "
        "P1..P9: part-time 4-hour shifts starting at 09:00 ... 17:00.\n"
        "Cover the hourly POS demand, at most 12 full-timers and at most 20 "
        "part-timers (2/3 of the 120 cashier-hours); minimize daily salary (TL).\n"
        "F1 has a lunch break, so it counts 0.5 during 12-13 and 13-14.")
    names = ["F1", "F2"] + [f"P{k}" for k in range(1, 10)]
    m.add_vars(names)
    m.set_objective({"F1": 1800, "F2": 2100, **{f"P{k}": 1200 for k in range(1, 10)}},
                    "min")
    demand = [4, 8, 10, 12, 14, 8, 8, 8, 10, 14, 14, 10]       # 09-10 ... 20-21
    # Part-time shift k works hours k-1 .. k+2 (0-based hour index 0 = 09-10)
    for h, need in enumerate(demand):
        row = {}
        if h <= 7:                       # F1 works 09-17
            row["F1"] = 0.5 if h in (3, 4) else 1.0
        if h >= 4:                       # F2 works 13-21
            row["F2"] = 1.0
        for k in range(1, 10):
            if k - 1 <= h <= k + 2:
                row[f"P{k}"] = 1.0
        m.add_constraint(row, ">=", need, f"POS_{9 + h:02d}-{10 + h:02d}")
    m.add_constraint({f"P{k}": 1 for k in range(1, 10)}, "<=", 20, "part_time_limit")
    m.add_constraint({"F1": 1, "F2": 1}, "<=", 12, "full_time_limit")
    m.make_integer_variant()          # whole cashiers
    return m


# ---------------------------------------------------------------------------
# 5. Cash flow planning
# ---------------------------------------------------------------------------
def p05():
    m = Model(
        "cash_flow", "5. Cash Flow Planning",
        "Textile manufacturer, August (month 1) to January (month 6), units of "
        "1000 TL.\nAi: open credit account, Vi: delayed payment, L: six-month "
        "fixed credit, Ii: cash position at month start, I7: final cash.\n"
        "Maximize final cash I7.")
    m.add_vars([f"A{i}" for i in range(1, 7)], None)
    m.add_vars([f"V{i}" for i in range(1, 7)], None)
    m.add_var("L", ub=800)
    m.add_vars([f"I{i}" for i in range(1, 8)])
    for i, u in enumerate([375, 525, 750, 900, 375, 0], start=1):
        m.ub[m._index[f"A{i}"]] = u
    for i, u in enumerate([800, 1000, 1000, 600, 400, 400], start=1):
        m.ub[m._index[f"V{i}"]] = u
    m.set_objective({"I7": 1}, "max")

    m.add_constraint({"L": 1, "A1": 1, "V1": 1, "I1": -1}, "==", -100, "month_1")
    rhs = [800, 900, 500, -1100, -1600]
    for k, r in zip(range(2, 7), rhs):
        m.add_constraint({f"I{k - 1}": 1.005, f"A{k}": 1, f"V{k}": 1, "L": -0.01,
                          f"A{k - 1}": -1.015, f"V{k - 1}": -1.031, f"I{k}": -1},
                         "==", r, f"month_{k}")
    m.add_constraint({"I6": 1.005, "L": -1.01, "A6": -1.015, "V6": -1.031, "I7": -1},
                     "==", 0, "end_of_planning")
    return m


# ---------------------------------------------------------------------------
# 6. Production planning - production / stock balancing
# ---------------------------------------------------------------------------
def p06():
    m = Model(
        "production_stock_balancing", "6. Production Planning - Production/Stock Balancing",
        "Electric motors, 4 months. Ai/Bi: production of models A/B, IAi/IBi: "
        "end-of-month inventory, Mi: overtime man-hours.\nMinimize production, "
        "inventory and overtime cost subject to demand, storage space, labor "
        "(at least 1800 man-hr, 2000 regular + overtime up to 1200).")
    ms = range(1, 5)
    for p in ("A", "B", "IA", "IB", "M"):
        m.add_vars([f"{p}{i}" for i in ms])
    cost_a, cost_b, cost_ot = [10, 10, 11, 12], [6, 6, 6.6, 7.2], [3, 3, 3.3, 3.6]
    obj = {}
    for i in ms:
        obj[f"A{i}"], obj[f"B{i}"] = cost_a[i - 1], cost_b[i - 1]
        obj[f"IA{i}"], obj[f"IB{i}"] = 0.25, 0.20
        obj[f"M{i}"] = cost_ot[i - 1]
    m.set_objective(obj, "min")

    demand_a, demand_b = [600, 700, 1200, 1300], [500, 1800, 1400, 1800]
    for i in ms:
        for model, dem, prod, inv in (("A", demand_a, "A", "IA"), ("B", demand_b, "B", "IB")):
            row = {f"{prod}{i}": 1, f"{inv}{i}": -1}
            if i > 1:
                row[f"{inv}{i - 1}"] = 1
            m.add_constraint(row, "==", dem[i - 1], f"balance_{model}{i}")
    for i in (1, 2, 3):
        m.add_constraint({f"IA{i}": 2, f"IB{i}": 1}, "<=", 3000, f"storage_{i}")
    m.add_constraint({"IA4": 1}, "==", 450, "final_stock_A")
    m.add_constraint({"IB4": 1}, "==", 300, "final_stock_B")
    for i in ms:
        m.add_constraint({f"A{i}": 1.3, f"B{i}": 0.9}, ">=", 1800, f"min_labor_{i}")
    for i in ms:
        m.add_constraint({f"A{i}": 1.3, f"B{i}": 0.9, f"M{i}": -1}, "<=", 2000,
                         f"max_labor_{i}")
    for i in ms:
        m.add_constraint({f"M{i}": 1}, "<=", 1200, f"max_overtime_{i}")
    m.make_integer_variant([f"{p}{i}" for p in ("A", "B", "IA", "IB") for i in ms])
    return m


# ---------------------------------------------------------------------------
# 7. Investment planning
# ---------------------------------------------------------------------------
def p07():
    m = Model(
        "investment_planning", "7. Investment Planning",
        "Six investment alternatives, 5-year budgets (1000 TL). xi = realized "
        "fraction of investment i (0..1).\nAt most one of Georgia (4) / "
        "Azerbaijan (5); Izmir facility (1) requires Turkey network (2); at "
        "least one plant project among 1, 3, 6.\nThe integer variant makes "
        "every xi binary (all-or-nothing investments).")
    names = [f"x{i}" for i in range(1, 7)]
    m.add_vars(names, ub=1)
    m.set_objective(dict(zip(names, [8000, 4000, 6000, 10000, 5000, 5500])), "max")
    cash = [[1000, 1000, 3000, 2000, 500, 1000],
            [2000, 500, 2000, 1000, 1000, 1500],
            [2700, 2000, 1000, 4000, 1000, 2000],
            [2000, 1000, 1000, 2000, 500, 1500],
            [1000, -400, 1000, 2000, -300, 500]]
    budget = [5000, 4500, 7000, 4000, 3000]
    for yr, (row, bud) in enumerate(zip(cash, budget), start=1):
        m.add_constraint(dict(zip(names, row)), "<=", bud, f"budget_year_{yr}")
    m.add_constraint({"x4": 1, "x5": 1}, "<=", 1, "georgia_or_azerbaijan")
    m.add_constraint({"x1": 1, "x2": -1}, "<=", 0, "izmir_needs_network")
    m.add_constraint({"x1": 1, "x3": 1, "x6": 1}, ">=", 1, "at_least_one_plant")
    m.make_integer_variant()
    return m


# ---------------------------------------------------------------------------
# 8. Job assignment
# ---------------------------------------------------------------------------
def p08():
    m = Model(
        "job_assignment", "8. Job Assignment",
        "7 candidates, 6 regions (New York, Tunis, Antalya, Paris, Moscow, Hong "
        "Kong). xij = 1 if candidate i is assigned to region j.\nMinimize the "
        "total wrong-answer percentage; every region gets exactly one manager, "
        "every candidate at most one region.")
    score = [[17, 30, 15, 13, 15, 21], [28, 14, 23, 20, 25, 18],
             [25, 22, 18, 19, 20, 27], [20, 16, 13, 18, 22, 20],
             [26, 27, 13, 29, 22, 26], [11, 25, 9, 37, 42, 12],
             [15, 23, 29, 11, 12, 19]]
    names = [f"x{i}{j}" for i in range(1, 8) for j in range(1, 7)]
    m.add_vars(names)
    m.set_objective({f"x{i}{j}": score[i - 1][j - 1]
                     for i in range(1, 8) for j in range(1, 7)}, "min")
    for i in range(1, 8):
        m.add_constraint({f"x{i}{j}": 1 for j in range(1, 7)}, "<=", 1, f"candidate_{i}")
    for j in range(1, 7):
        m.add_constraint({f"x{i}{j}": 1 for i in range(1, 8)}, "==", 1, f"region_{j}")
    m.make_integer_variant()
    return m


# ---------------------------------------------------------------------------
# 9. Advertising planning
# ---------------------------------------------------------------------------
def p09():
    m = Model(
        "advertising_planning", "9. Advertising Planning",
        "Media plan (costs in 1000 TL, audience in 1000 persons). Maximize "
        "potential customers reached with a 500 (1000 TL) budget, at least "
        "2,000,000 high-income customers, TV <= 300, print <= 200, at least "
        "3 ads per TV channel and per newspaper, at most 3 per magazine.")
    names = ["TP1", "T1", "TP2", "T2", "R1", "G1", "G2", "M1", "M2"]
    cost = [30, 20, 27, 18, 5, 16, 12, 7.5, 7]
    reach = [5000, 3000, 4000, 2500, 400, 2300, 1300, 500, 600]
    high = [75, 60, 100, 75, 24, 50, 49, 60, 55]
    m.add_vars(names)
    m.set_objective(dict(zip(names, reach)), "max")
    m.add_constraint(dict(zip(names, cost)), "<=", 500, "budget")
    m.add_constraint(dict(zip(names, high)), ">=", 2000, "high_income_reach")
    m.add_constraint({"TP1": 30, "T1": 20, "TP2": 27, "T2": 18}, "<=", 300, "tv_budget")
    m.add_constraint({"G1": 16, "G2": 12, "M1": 7.5, "M2": 7}, "<=", 200, "print_budget")
    m.add_constraint({"TP1": 1, "T1": 1}, ">=", 3, "tv1_min_ads")
    m.add_constraint({"TP2": 1, "T2": 1}, ">=", 3, "tv2_min_ads")
    m.add_constraint({"G1": 1}, ">=", 3, "paper1_min_ads")
    m.add_constraint({"G2": 1}, ">=", 3, "paper2_min_ads")
    m.add_constraint({"M1": 1}, "<=", 3, "magazine1_max_ads")
    m.add_constraint({"M2": 1}, "<=", 3, "magazine2_max_ads")
    m.make_integer_variant()
    return m


# ---------------------------------------------------------------------------
# 10. Assembly line balancing
# ---------------------------------------------------------------------------
def p10():
    m = Model(
        "assembly_line_balancing", "10. Production Planning - Assembly Line Balancing",
        "xij = weekly hours department i spends on part j; y = number of final "
        "assemblies (limited by the scarcest part).\nMaximize y.")
    m.add_vars(["x11", "x12", "x13", "x21", "x22", "x23", "y"])
    m.set_objective({"y": 1}, "max")
    m.add_constraint({"x11": 8, "x21": 6, "y": -1}, ">=", 0, "part_1_output")
    m.add_constraint({"x12": 5, "x22": 12, "y": -1}, ">=", 0, "part_2_output")
    m.add_constraint({"x13": 10, "x23": 4, "y": -1}, ">=", 0, "part_3_output")
    m.add_constraint({"x11": 1, "x12": 1, "x13": 1}, "<=", 100, "dept_1_capacity")
    m.add_constraint({"x21": 1, "x22": 1, "x23": 1}, "<=", 80, "dept_2_capacity")
    return m


# ---------------------------------------------------------------------------
# 11. Agricultural planning - feed mix
# ---------------------------------------------------------------------------
def p11():
    m = Model(
        "feed_mix", "11. Agricultural Planning - A Feed Mix Problem",
        "Pounds of limestone (x1), corn (x2), soybean meal (x3). Minimize cost "
        "subject to total feed >= 20000 lb, calcium 0.8%..1.2%, protein >= 22%, "
        "fiber <= 5% (percentages of the total mix weight).")
    m.add_vars(["x1", "x2", "x3"])
    m.set_objective({"x1": 0.04, "x2": 0.15, "x3": 0.40}, "min")
    m.add_constraint({"x1": 1, "x2": 1, "x3": 1}, ">=", 20000, "total_feed")

    def share(content, pct):
        """content_i - pct for each ingredient (nutrient >/< pct * total)."""
        return {f"x{i + 1}": content[i] - pct for i in range(3)}

    calcium, protein, fiber = [0.38, 0.001, 0.002], [0, 0.09, 0.50], [0, 0.02, 0.08]
    m.add_constraint(share(calcium, 0.008), ">=", 0, "calcium_min")
    m.add_constraint(share(calcium, 0.012), "<=", 0, "calcium_max")
    m.add_constraint(share(protein, 0.22), ">=", 0, "protein_min")
    m.add_constraint(share(fiber, 0.05), "<=", 0, "fiber_max")
    return m


ALL_PROBLEMS = [p01, p02, p03, p04, p05, p06, p07, p08, p09, p10, p11]


def build_all(out_dir=OUT_DIR):
    for k, builder in enumerate(ALL_PROBLEMS, start=1):
        model = builder()
        folder = os.path.join(out_dir, f"{k:02d}_{model.name}")
        model.export(folder)
        print(f"  {folder}  ({len(model.var_names)} variables)")


if __name__ == "__main__":
    print("Writing problem folders:")
    build_all()
