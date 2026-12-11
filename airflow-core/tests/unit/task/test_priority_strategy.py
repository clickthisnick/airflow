# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

from __future__ import annotations

from unittest import mock

import pytest

from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.sdk import DAG
from airflow.task.priority_strategy import (
    PriorityWeightStrategy,
    _AbsolutePriorityWeightStrategy,
    _DownstreamPriorityWeightStrategy,
    _UpstreamPriorityWeightStrategy,
    get_builtin_priority_weight,
)

from tests_common.test_utils.dag import create_scheduler_dag

STRATEGIES = {
    "downstream": _DownstreamPriorityWeightStrategy,
    "upstream": _UpstreamPriorityWeightStrategy,
    "absolute": _AbsolutePriorityWeightStrategy,
}


def _make_dag(dag_id: str = "weights", *, extra_weight: int = 0):
    """A diamond ``a >> (b, c) >> d`` with distinct weights, so every strategy gives a distinct answer."""
    with DAG(dag_id=dag_id, schedule=None) as dag:
        a = EmptyOperator(task_id="a", priority_weight=1)
        b = EmptyOperator(task_id="b", priority_weight=2)
        c = EmptyOperator(task_id="c", priority_weight=3)
        d = EmptyOperator(task_id="d", priority_weight=4 + extra_weight)
        a >> [b, c] >> d
    return create_scheduler_dag(dag)


def _uncached_weight(strategy: PriorityWeightStrategy, task) -> int:
    ti = mock.Mock(task=task)
    return strategy.get_weight(ti)


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_cached_weights_match_the_strategy(name):
    strategy = STRATEGIES[name]()
    dag = _make_dag()
    for task in dag.task_dict.values():
        expected = _uncached_weight(strategy, task)
        # Twice: the second answer comes from the cache.
        assert get_builtin_priority_weight(task, strategy) == expected
        assert get_builtin_priority_weight(task, strategy) == expected


def test_downstream_and_upstream_are_cached_separately():
    dag = _make_dag()
    b = dag.task_dict["b"]
    assert get_builtin_priority_weight(b, _DownstreamPriorityWeightStrategy()) == 2 + 4
    assert get_builtin_priority_weight(b, _UpstreamPriorityWeightStrategy()) == 2 + 1
    assert get_builtin_priority_weight(b, _DownstreamPriorityWeightStrategy()) == 2 + 4


def test_the_relatives_are_walked_once_per_task():
    dag = _make_dag()
    a = dag.task_dict["a"]
    strategy = _DownstreamPriorityWeightStrategy()
    with mock.patch.object(type(a), "get_flat_relative_ids", autospec=True, return_value={"b"}) as walk:
        first = get_builtin_priority_weight(a, strategy)
        second = get_builtin_priority_weight(a, strategy)
    assert first == second == 1 + 2
    assert walk.call_count == 1


def test_dag_versions_do_not_share_entries():
    old = _make_dag("versioned")
    new = _make_dag("versioned", extra_weight=10)  # same dag_id, a changed task weight
    strategy = _UpstreamPriorityWeightStrategy()
    assert get_builtin_priority_weight(old.task_dict["d"], strategy) == 4 + 1 + 2 + 3
    assert get_builtin_priority_weight(new.task_dict["d"], strategy) == 14 + 1 + 2 + 3
    # Asking the old version again does not return the new version's answer.
    assert get_builtin_priority_weight(old.task_dict["d"], strategy) == 4 + 1 + 2 + 3


def test_custom_strategies_are_not_cached():
    calls = []

    class Counting(PriorityWeightStrategy):
        def get_weight(self, ti):
            calls.append(ti)
            return 42

    class SubclassOfBuiltin(_DownstreamPriorityWeightStrategy):
        pass

    task = _make_dag().task_dict["a"]
    assert get_builtin_priority_weight(task, Counting()) is None
    assert get_builtin_priority_weight(task, SubclassOfBuiltin()) is None
    assert calls == []


def test_authoring_dag_is_not_cached():
    """An SDK Dag can still gain tasks, so its weights must be recomputed."""
    with DAG(dag_id="authoring", schedule=None):
        a = EmptyOperator(task_id="a", priority_weight=1)
        b = EmptyOperator(task_id="b", priority_weight=2)
        a >> b
    strategy = _DownstreamPriorityWeightStrategy()
    assert get_builtin_priority_weight(a, strategy) is None
