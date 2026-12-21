# SPDX-FileCopyrightText: 2024-2026 Inverse Materials Design Group
# SPDX-License-Identifier: MIT
# This file is part of MatRiFFlow.

"""Type list splits and retain the other public model selection exports."""

from numpy.random import RandomState

from ._classification_threshold import (
    FixedThresholdClassifier as FixedThresholdClassifier,
    TunedThresholdClassifierCV as TunedThresholdClassifierCV,
)
from ._plot import (
    LearningCurveDisplay as LearningCurveDisplay,
    ValidationCurveDisplay as ValidationCurveDisplay,
)
from ._search import (
    GridSearchCV as GridSearchCV,
    ParameterGrid as ParameterGrid,
    ParameterSampler as ParameterSampler,
    RandomizedSearchCV as RandomizedSearchCV,
)
from ._search_successive_halving import (
    HalvingGridSearchCV as HalvingGridSearchCV,
    HalvingRandomSearchCV as HalvingRandomSearchCV,
)
from ._split import (
    BaseCrossValidator as BaseCrossValidator,
    BaseShuffleSplit as BaseShuffleSplit,
    GroupKFold as GroupKFold,
    GroupShuffleSplit as GroupShuffleSplit,
    KFold as KFold,
    LeaveOneGroupOut as LeaveOneGroupOut,
    LeaveOneOut as LeaveOneOut,
    LeavePGroupsOut as LeavePGroupsOut,
    LeavePOut as LeavePOut,
    PredefinedSplit as PredefinedSplit,
    RepeatedKFold as RepeatedKFold,
    RepeatedStratifiedKFold as RepeatedStratifiedKFold,
    ShuffleSplit as ShuffleSplit,
    StratifiedGroupKFold as StratifiedGroupKFold,
    StratifiedKFold as StratifiedKFold,
    StratifiedShuffleSplit as StratifiedShuffleSplit,
    TimeSeriesSplit as TimeSeriesSplit,
    check_cv as check_cv,
)
from ._validation import (
    cross_val_predict as cross_val_predict,
    cross_val_score as cross_val_score,
    cross_validate as cross_validate,
    learning_curve as learning_curve,
    permutation_test_score as permutation_test_score,
    validation_curve as validation_curve,
)


def train_test_split[T](
        *arrays: list[T],
        test_size: float | int | None=None,
        train_size: float | int | None=None,
        random_state: int | RandomState | None=None,
        shuffle: bool=True,
        stratify: object | None=None) -> list[list[T]]:
    """Return train and test lists for each input list, in input order."""
    ...
