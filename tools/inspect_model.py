import sys, mujoco
m = mujoco.MjModel.from_xml_path(sys.argv[1])
print("nq", m.nq, "nv", m.nv, "nu", m.nu, "nbody", m.nbody, "ncam", m.ncam, "nkey", m.nkey, "timestep", m.opt.timestep)
print("== joints")
for j in range(m.njnt):
    print(j, m.joint(j).name, "type", m.jnt_type[j], "range", m.jnt_range[j].round(3), "qposadr", m.jnt_qposadr[j])
print("== actuators")
for a in range(m.nu):
    trn = m.actuator_trnid[a,0]; tt = m.actuator_trntype[a]
    tname = m.joint(trn).name if tt==0 else (m.tendon(trn).name if tt==3 else str(trn))
    print(a, m.actuator(a).name, "trntype", tt, "->", tname, "ctrlrange", m.actuator_ctrlrange[a].round(3), "gain", m.actuator_gainprm[a,:1].round(1), "bias", m.actuator_biasprm[a,:3].round(1))
print("== cameras")
for c in range(m.ncam):
    print(c, m.camera(c).name, "body", m.body(m.cam_bodyid[c]).name, "fovy", m.cam_fovy[c], "res", m.cam_resolution[c])
print("== sites")
for s in range(m.nsite):
    print(s, m.site(s).name, "body", m.body(m.site_bodyid[s]).name)
print("== keyframes")
for k in range(m.nkey):
    print(k, m.key(k).name)
print("== tendons", [m.tendon(t).name for t in range(m.ntendon)])
print("== equality", m.neq, [ (m.eq_type[e], m.equality(e).name) for e in range(m.neq)])
print("== bodies")
for b in range(m.nbody):
    print(b, m.body(b).name, "parent", m.body(m.body_parentid[b]).name)
