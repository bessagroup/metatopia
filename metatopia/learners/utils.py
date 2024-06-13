from metatopia.learners import CAVIA, MAML, Reptile


def get_learner_by_name(learner_name):
    learners = {"MAML": MAML, "Reptile": Reptile, "CAVIA": CAVIA}
    try:
        return learners[learner_name]
    except KeyError:
        raise ValueError(f"Unknown learner: {learner_name}")
