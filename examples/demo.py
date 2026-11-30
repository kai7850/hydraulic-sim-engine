"""最小示例：两段串联管路，对比平方阻力与线性阻力的流量差别。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulate import case_series, solve

for model in ("turbulent", "laminar"):
    net = case_series(model)
    sol = solve(net)
    print("%-10s 收敛=%s  迭代 %d 次  中间压力 %.4f bar  流量 %.4f L/min  残差 %.2e"
          % (model, sol.converged, sol.iterations, sol.pressures[1],
             sol.flows["e_in"], sol.max_residual))

print("同样的 10 bar 压差、同样的管阻，两种阻力模型算出的流量差了十几倍。")
