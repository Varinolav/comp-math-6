import math
import matplotlib.pyplot as plt



def f1(x, y):
    return y


def exact1(x, x0, y0):
    return y0 * math.exp(x - x0)


def f2(x, y):
    return -2.0 * x * y


def exact2(x, x0, y0):
    return y0 * math.exp(-(x * x - x0 * x0))


def f3(x, y):
    return x + y


def exact3(x, x0, y0):
    c = (y0 + x0 + 1.0) / math.exp(x0)
    return c * math.exp(x) - x - 1.0


ODES = [
    ("y' = y", f1, exact1),
    ("y' = -2*x*y", f2, exact2),
    ("y' = x + y", f3, exact3),
]


def make_grid(x0, xn, h):
    if xn <= x0 or h <= 0:
        return None
    n = int(math.floor((xn - x0) / h + 1e-12))
    if n < 1:
        n = 1
    h_eff = (xn - x0) / n
    xs = [x0 + i * h_eff for i in range(n + 1)]
    return xs, h_eff


def euler(f, xs, y0):
    ys = [y0]
    y = y0
    for i in range(len(xs) - 1):
        h = xs[i + 1] - xs[i]
        y = y + h * f(xs[i], y)
        ys.append(y)
    return ys


def rk4(f, xs, y0):
    ys = [y0]
    y = y0
    for i in range(len(xs) - 1):
        h = xs[i + 1] - xs[i]
        xi = xs[i]
        k1 = h * f(xi, y)
        k2 = h * f(xi + h / 2.0, y + k1 / 2.0)
        k3 = h * f(xi + h / 2.0, y + k2 / 2.0)
        k4 = h * f(xi + h, y + k3)
        y = y + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        ys.append(y)
    return ys


def rk4_start(f, xs, y0, n_start):
    ys = [y0]
    y = y0
    for i in range(n_start):
        h = xs[i + 1] - xs[i]
        xi = xs[i]
        k1 = h * f(xi, y)
        k2 = h * f(xi + h / 2.0, y + k1 / 2.0)
        k3 = h * f(xi + h / 2.0, y + k2 / 2.0)
        k4 = h * f(xi + h, y + k3)
        y = y + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        ys.append(y)
    return ys


def milne(f, xs, y0):
    n = len(xs) - 1
    if n < 4:
        return rk4(f, xs, y0)
    ys = rk4_start(f, xs, y0, 3)
    fs = [f(xs[i], ys[i]) for i in range(4)]
    for i in range(4, n + 1):
        h = xs[i] - xs[i - 1]
        x_i = xs[i]
        y_pred = ys[i - 4] + 4.0 * h / 3.0 * (2.0 * fs[1] - fs[2] + 2.0 * fs[3])
        f_pred = f(x_i, y_pred)
        y_corr = ys[i - 2] + h / 3.0 * (fs[2] + 4.0 * fs[3] + f_pred)
        ys.append(y_corr)
        fs_new = f(x_i, y_corr)
        fs = [fs[1], fs[2], fs[3], fs_new]
    return ys


def runge_estimate(y_end_coarse, y_end_fine, p):
    return abs(y_end_coarse - y_end_fine) / (2.0 ** p - 1.0)


def adapt_step_runge(f, x0, xn, y0, h_init, eps, p_euler, p_rk4, h_min=1e-12, max_iter=40):
    h = h_init
    xs = h_eff = None
    y_e = y_r = None
    r_e = r_r = math.inf

    for _ in range(max_iter):
        g = make_grid(x0, xn, h)
        if g is None:
            break
        xs, h_eff = g

        g_fine = make_grid(x0, xn, h / 2.0)
        if g_fine is None:
            break
        xs_fine, _ = g_fine

        y_e = euler(f, xs, y0)
        y_e_f = euler(f, xs_fine, y0)
        y_r = rk4(f, xs, y0)
        y_r_f = rk4(f, xs_fine, y0)

        r_e = runge_estimate(y_e[-1], y_e_f[-1], p_euler)
        r_r = runge_estimate(y_r[-1], y_r_f[-1], p_rk4)
        if r_e <= eps and r_r <= eps:
            return xs, h_eff, y_e, y_r, r_e, r_r

        h /= 2.0
        if h < h_min:
            break

    return xs, h_eff, y_e, y_r, r_e, r_r


def max_error_exact(ys, xs, exact_fn, x0, y0):
    err = 0.0
    for x, y in zip(xs, ys):
        yt = exact_fn(x, x0, y0)
        d = abs(yt - y)
        if d > err:
            err = d
    return err


def read_float(prompt):
    s = input(prompt).strip()

    return float(s.replace(",", "."))


def read_int(prompt):
    s = input(prompt).strip()
    return int(s)


def main():
    print("ЛР6")
    for i, (name, _, _) in enumerate(ODES):
        print(f"  {i + 1}) {name}")
    k = read_int("Номер ОДУ (1-3): ")
    if k < 1 or k > len(ODES):
        print("Некорректный номер, беру 1")
        k = 1
    name, f, exact = ODES[k - 1]

    x0 = read_float("x0: ")
    y0 = read_float("y(x0)=y0: ")
    xn = read_float("xn (конец интервала): ")
    h = read_float("шаг h: ")
    eps = read_float("точность eps: ")

    if eps < 0:
        print('eps должен быть больше нуля.')
        return

    if xn <= x0:
        print("Ошибка: xn должен быть > x0")
        return
    if h <= 0:
        print("Ошибка: h > 0")
        return

    if h > xn - x0:
        print("Ошибка: h больше длины интервала.")
        return

    p_euler = 1
    p_rk4 = 4

    xs, h_eff, y_e, y_r, r_e, r_r = adapt_step_runge(
        f, x0, xn, y0, h, eps, p_euler, p_rk4
    )
    if xs is None:
        print("Ошибка сетки")
        return

    y_m = milne(f, xs, y0)

    err_m = max_error_exact(y_m, xs, exact, x0, y0)

    print()
    print("ОДУ:", name)
    print(f"Сетка: x0={x0}, xn={xn}, число шагов={len(xs) - 1}")
    print(f"  итоговый шаг h: {h_eff}")
    print()
    print("Правило Рунге (на конце интервала):")
    print(f"  Эйлер: R = {r_e}  (p={p_euler})")
    print(f"  РК4:   R = {r_r}  (p={p_rk4})")
    print(f"  Заданная eps: {eps}")
    if r_e > eps or r_r > eps:
        print("  Внимание: eps не достигнута (достигнут минимальный шаг)")
    print()
    print(f"  Погрешность Милна = {err_m}")
    print()
    print(f"i x Эйлер РК4 Милн точное")
    for i in range(len(xs)):
        yt = exact(xs[i], x0, y0)
        print(f"{i} {xs[i]} {y_e[i]} {y_r[i]} {y_m[i]} {yt}")


    plt.figure(figsize=(8, 5))
    ye = [exact(x, x0, y0) for x in xs]
    plt.plot(xs, ye, "k-", label="точное", linewidth=2)
    plt.plot(xs, y_e, "b--", label="Эйлер", linewidth=1.5)
    plt.plot(xs, y_r, "g-.", label="РК4", linewidth=1.5)
    plt.plot(xs, y_m, "r:", label="Милн", linewidth=2)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(name)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("plot.png", dpi=150)
    print()
    plt.show()

if __name__ == "__main__":
    main()
