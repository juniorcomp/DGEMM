"""Independent scalar reference; no benchmark module is imported here."""
import math


def validate_numeric(multiply, torch_module=None, device=None, n=32):
    """Check every element with identical deterministic inputs across backends."""
    a = [[((3*i+5*j) % 17-8)/8.0 for j in range(n)] for i in range(n)]
    b = [[((7*i+2*j) % 19-9)/8.0 for j in range(n)] for i in range(n)]
    expected = [[math.fsum(a[i][k]*b[k][j] for k in range(n))
                 for j in range(n)] for i in range(n)]
    if torch_module is None:
        actual, _ = multiply(a, b)
    else:
        ta = torch_module.tensor(a, dtype=torch_module.float64, device=device)
        tb = torch_module.tensor(b, dtype=torch_module.float64, device=device)
        result, _ = multiply(ta, tb)
        actual = result.detach().cpu().tolist()
    if len(actual) != n or any(len(row) != n for row in actual):
        raise ValueError("Numerical validation failed: unexpected matrix shape")
    for i in range(n):
        for j in range(n):
            value, reference = actual[i][j], expected[i][j]
            if (not math.isfinite(value) or not math.isfinite(reference)
                    or abs(value-reference) > 1e-10+1e-10*abs(reference)):
                raise ValueError(f"Numerical validation failed: row={i} col={j} "
                                 f"actual={value} expected={reference}")
    print(f"Numerical validation passed: N={n} atol=1e-10 rtol=1e-10")
