"""Runner: World3 seed-0 paper reproduction (tied policy sampling, 10 paper features)."""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import faulthandler
faulthandler.dump_traceback_later(6 * 3600, exit=True)  # 6h watchdog (a 50-min timer killed the first attempt)

import sdlib  # noqa: E402

res = sdlib.run_case("world3", seed=0, policy_mode="tied", features_mode="paper")
print("LEAVES:", res["meta"]["n_leaves"], flush=True)
for lid, txt in sorted(res["rules"].items(), key=lambda kv: kv[0]):
    print(res["names"][int(lid)], "|", txt.replace("\n", " ; "), flush=True)
print("DONE", flush=True)
