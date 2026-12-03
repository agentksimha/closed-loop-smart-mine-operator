# Lumped thermal model of a coolant loop

A simple heat balance for engine coolant is

C_c * dT_c/dt = Q_engine - Q_cooling

where C_c is the thermal capacity of the coolant and engine mass in J/K, T_c is coolant temperature in degC, Q_engine is heat rejected to the coolant in W, and Q_cooling is heat removed by the radiator in W.

Radiator heat rejection is approximated by Q_cooling = UA * (T_c - T_ambient), where UA is the effective heat-transfer conductance in W/K.

Steady state occurs when Q_engine = Q_cooling, giving T_c = T_ambient + Q_engine / UA. If UA falls because of fouled fins, low coolant level or a failing fan drive, the steady-state coolant temperature rises under the same engine load.

Assumptions: single lumped mass, constant UA over the interval, ambient temperature constant.
