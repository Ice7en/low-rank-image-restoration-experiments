"""对应 §7.1、附录 B 的精确秩二构造。切线核按物理位置分块，SymPy 以有理数计算观测核、跨区域核和两组缺失导数。"""
from itertools import product

from sympy import Matrix, Rational, eye, trace


def evaluate(a,b,c):
    coords = list(product(range(len(a)),range(len(b)),range(len(c))))
    output, jac = [], []
    for i,j,k in coords:
        output.append(trace(a[i]*b[j]*c[k]))
        derivatives = ((b[j]*c[k]).T,(c[k]*a[i]).T,(a[i]*b[j]).T)
        row = [value for block,active,derivative in zip((a,b,c),(i,j,k),derivatives)
               for p in range(len(block)) for value in (list(derivative) if p==active else [0]*4)]
        jac.append(row)
    return coords, output, Matrix(jac)




def main():
    a = [eye(2),Matrix([[1,2],[0,1]]),Matrix([[0,1],[1,1]])]
    b = [u.T for u in a]
    c = [Matrix([[1,0],[0,2]]),Matrix([[2,1],[1,1]])]
    pairs = []
    for s in [Rational(2),Rational(1,2)]:
        coords, output, jac = evaluate([s*p for p in a],[p/s for p in b],c)
        observed = [i for i,(x,y,z) in enumerate(coords) if x==y]
        missing = [i for i in range(len(coords)) if i not in observed]
        jo,jm = jac[observed,:],jac[missing,:]
        koo,kmo = jo*jo.T,jm*jo.T
        eo = Matrix([int(coords[i]==(0,0,0)) for i in observed])
        em = Matrix([int(coords[i]==(0,1,0))-int(coords[i]==(1,0,0)) for i in missing])
        velocity = -kmo*eo
        pairs.append((s,output,koo,kmo,(em.T*velocity)[0],velocity))
    assert pairs[0][1]==pairs[1][1] and pairs[0][2]==pairs[1][2] and pairs[0][3]!=pairs[1][3]
    assert pairs[0][4]==-pairs[1][4]==Rational(75,4)
    coordinate_ranks = [Matrix([list(m) for m in t]).rank() for t in (a,b,c)]
    assert coordinate_ranks==[3,3,2]
    dims=[3,3,2]
    output_ranks = []
    for mode,n in enumerate(dims):
        output_ranks.append(Matrix([[value for point,value in zip(coords,pairs[0][1]) if point[mode]==ix]
                                    for ix in range(n)]).rank())
    assert output_ranks==[3,3,2]
    print(f"K_OO = {pairs[0][2]}")
    for s, _, _, k_mo, rate, velocity in pairs:
        print(f"s = {s}, K_MO = {k_mo}, 缺失速度 = {velocity.T}, dL_M = {rate}")
    print("Exact rational witness: full output mode ranks, equal complete observed kernels, rates +75/4 and -75/4.")


if __name__=="__main__":
    main()
