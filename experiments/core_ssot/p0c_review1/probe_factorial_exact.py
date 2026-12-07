# Which n! are exact as a sequential double product, and does (double)(long n!) equal it?
import math
for n in range(1, 26):
    d = 1.0
    for k in range(2, n + 1):
        d *= k
    exact = (d == math.factorial(n))
    fits_long = math.factorial(n) < 2**63
    fits_int = math.factorial(n) < 2**31
    print(n, "double_seq_exact=", exact, "fits_int32=", fits_int, "fits_int64=", fits_long,
          "double(n!)==seq:", float(math.factorial(n)) == d if fits_long else None)
