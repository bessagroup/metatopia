from metatopia.learners import MAML, Reptile, VRReptile


def get_learner_by_name(learner_name):
    learners = {"MAML": MAML, "Reptile": Reptile, "VRReptile": VRReptile}
    try:
        return learners[learner_name]
    except KeyError:
        raise ValueError(f"Unknown learner: {learner_name}")
