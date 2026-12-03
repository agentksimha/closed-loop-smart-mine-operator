# Hydraulic power

The hydraulic power delivered by a pump or consumed by an actuator is

P_h = dp * Q

where P_h is hydraulic power in W, dp is the pressure difference in Pa, and Q is the volumetric flow rate in m3/s.

For field units, P_h [kW] = dp [bar] * Q [L/min] / 600.

Assumptions: incompressible fluid, steady flow, losses ignored. Pump input power is P_in = P_h / eta_overall, where eta_overall is the product of volumetric and mechanical efficiency.

# Actuator force

The force produced by a hydraulic cylinder is F = p * A, where p is the working pressure in Pa and A is the piston area in m2. Net force available to move the load is F_net = p * A - F_friction - F_load.

# Internal leakage

Internal leakage across worn seals or pump components reduces effective flow delivered to the actuator. Leakage flow is roughly proportional to pressure difference for laminar leakage paths: Q_leak = C_leak * dp, where C_leak is a leakage coefficient that grows with wear. Leakage converts hydraulic energy into heat, so the oil temperature rises.
