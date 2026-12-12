#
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

from typing import TYPE_CHECKING

import pendulum
import pytest
from sqlalchemy import func, select, update

from airflow import settings
from airflow.exceptions import AirflowException, PoolNotFound
from airflow.models.pool import Pool, normalize_pool_name_for_stats
from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.utils.session import create_session
from airflow.utils.sqlalchemy import get_dialect_name
from airflow.utils.state import State

from tests_common.test_utils.asserts import capture_orm_selects
from tests_common.test_utils.db import (
    clear_db_dags,
    clear_db_pools,
    clear_db_runs,
    set_default_pool_slots,
)

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from airflow.models.team import Team

pytestmark = pytest.mark.db_test

DEFAULT_DATE = pendulum.datetime(2016, 1, 1, tz="UTC")


class TestPool:
    USER_POOL_COUNT = 2
    TOTAL_POOL_COUNT = USER_POOL_COUNT + 1  # including default_pool

    @staticmethod
    def clean_db():
        clear_db_dags()
        clear_db_runs()
        clear_db_pools()

    def setup_method(self):
        self.clean_db()
        self.pools = []

    def add_pools(self):
        self.pools = [Pool.get_default_pool()]
        for i in range(self.USER_POOL_COUNT):
            name = f"experimental_{i + 1}"
            pool = Pool(
                pool=name,
                slots=i,
                description=name,
                include_deferred=False,
            )
            self.pools.append(pool)
        with create_session() as session:
            session.add_all(self.pools)

    def teardown_method(self):
        self.clean_db()

    def test_open_slots(self, dag_maker):
        pool = Pool(pool="test_pool", slots=5, include_deferred=False)
        with dag_maker(
            dag_id="test_open_slots",
            start_date=DEFAULT_DATE,
        ):
            op1 = EmptyOperator(task_id="dummy1", pool="test_pool")
            op2 = EmptyOperator(task_id="dummy2", pool="test_pool")
            op3 = EmptyOperator(task_id="dummy3", pool="test_pool")

        dr = dag_maker.create_dagrun()

        ti1 = dr.get_task_instance(task_id=op1.task_id)
        ti2 = dr.get_task_instance(task_id=op2.task_id)
        ti3 = dr.get_task_instance(task_id=op3.task_id)
        ti1.state = State.RUNNING
        ti2.state = State.QUEUED
        ti3.state = State.DEFERRED

        session = settings.Session()
        session.add(pool)
        session.merge(ti1)
        session.merge(ti2)
        session.merge(ti3)
        session.commit()
        session.close()

        assert pool.open_slots() == 3
        assert pool.running_slots() == 1
        assert pool.queued_slots() == 1
        assert pool.occupied_slots() == 2
        assert pool.deferred_slots() == 1
        assert pool.slots_stats() == {
            "default_pool": {
                "open": 128,
                "queued": 0,
                "total": 128,
                "running": 0,
                "scheduled": 0,
                "deferred": 0,
            },
            "test_pool": {
                "open": 3,
                "queued": 1,
                "running": 1,
                "deferred": 1,
                "scheduled": 0,
                "total": 5,
            },
        }

    def test_open_slots_including_deferred(self, dag_maker):
        pool = Pool(pool="test_pool", slots=5, include_deferred=True)
        with dag_maker(
            dag_id="test_open_slots_including_deferred",
            start_date=DEFAULT_DATE,
        ):
            op1 = EmptyOperator(task_id="dummy1", pool="test_pool")
            op2 = EmptyOperator(task_id="dummy2", pool="test_pool")

        dr = dag_maker.create_dagrun()

        ti1 = dr.get_task_instance(task_id=op1.task_id)
        ti2 = dr.get_task_instance(task_id=op2.task_id)
        ti1.state = State.RUNNING
        ti2.state = State.DEFERRED

        session = settings.Session()
        session.add(pool)
        session.merge(ti1)
        session.merge(ti2)
        session.commit()
        session.close()

        assert pool.open_slots() == 3
        assert pool.running_slots() == 1
        assert pool.queued_slots() == 0
        assert pool.deferred_slots() == 1
        assert pool.occupied_slots() == 2
        assert pool.slots_stats() == {
            "default_pool": {
                "open": 128,
                "queued": 0,
                "total": 128,
                "running": 0,
                "scheduled": 0,
                "deferred": 0,
            },
            "test_pool": {
                "open": 3,
                "queued": 0,
                "running": 1,
                "deferred": 1,
                "scheduled": 0,
                "total": 5,
            },
        }

    def test_infinite_slots(self, dag_maker):
        pool = Pool(pool="test_pool", slots=-1, include_deferred=False)
        with dag_maker(
            dag_id="test_infinite_slots",
        ):
            op1 = EmptyOperator(task_id="dummy1", pool="test_pool")
            op2 = EmptyOperator(task_id="dummy2", pool="test_pool")

        dr = dag_maker.create_dagrun()
        ti1 = dr.get_task_instance(op1.task_id)
        ti2 = dr.get_task_instance(op2.task_id)
        ti1.state = State.RUNNING
        ti2.state = State.QUEUED

        session = settings.Session()
        session.add(pool)
        session.merge(ti1)
        session.merge(ti2)
        session.commit()
        session.close()

        assert float("inf") == pool.open_slots()
        assert pool.running_slots() == 1
        assert pool.queued_slots() == 1
        assert pool.occupied_slots() == 2
        assert pool.slots_stats() == {
            "default_pool": {
                "open": 128,
                "queued": 0,
                "total": 128,
                "running": 0,
                "scheduled": 0,
                "deferred": 0,
            },
            "test_pool": {
                "open": float("inf"),
                "queued": 1,
                "running": 1,
                "total": float("inf"),
                "scheduled": 0,
                "deferred": 0,
            },
        }

    def test_default_pool_open_slots(self, dag_maker):
        set_default_pool_slots(5)
        assert Pool.get_default_pool().open_slots() == 5

        with dag_maker(
            dag_id="test_default_pool_open_slots",
        ):
            op1 = EmptyOperator(task_id="dummy1")
            op2 = EmptyOperator(task_id="dummy2", pool_slots=2)
            op3 = EmptyOperator(task_id="dummy3")

        dr = dag_maker.create_dagrun()
        ti1 = dr.get_task_instance(op1.task_id)
        ti2 = dr.get_task_instance(op2.task_id)
        ti3 = dr.get_task_instance(op3.task_id)
        ti1.state = State.RUNNING
        ti2.state = State.QUEUED
        ti3.state = State.SCHEDULED

        session = settings.Session()
        session.merge(ti1)
        session.merge(ti2)
        session.merge(ti3)
        session.commit()
        session.close()

        assert Pool.get_default_pool().open_slots() == 2
        assert Pool.slots_stats() == {
            "default_pool": {
                "open": 2,
                "queued": 2,
                "total": 5,
                "running": 1,
                "scheduled": 1,
                "deferred": 0,
            }
        }

    def test_unfiltered_slots_stats_uses_backend_query_shape(self, session):
        with capture_orm_selects("task_instance") as statements:
            Pool.slots_stats(session=session)

        assert len(statements) == 1
        if get_dialect_name(session) == "mysql":
            assert "JOIN task_instance ON task_instance.pool = slot_pool.pool" in statements[0]
        else:
            assert "FROM task_instance" in statements[0]
            assert "JOIN slot_pool" not in statements[0]

    @pytest.mark.parametrize(
        ("include_scheduled", "expected_scheduled"),
        [
            pytest.param(True, 1, id="include_scheduled"),
            pytest.param(False, 0, id="exclude_scheduled"),
        ],
    )
    def test_slots_stats_include_scheduled(self, include_scheduled, expected_scheduled, dag_maker, session):
        set_default_pool_slots(5)
        with dag_maker(dag_id="test_slots_stats_include_scheduled", session=session):
            EmptyOperator(task_id="running")
            EmptyOperator(task_id="queued", pool_slots=2)
            EmptyOperator(task_id="scheduled")
        dr = dag_maker.create_dagrun(session=session)
        states = {"running": State.RUNNING, "queued": State.QUEUED, "scheduled": State.SCHEDULED}
        for ti in dr.get_task_instances(session=session):
            ti.state = states[ti.task_id]
        session.flush()

        assert Pool.slots_stats(include_scheduled=include_scheduled, session=session) == {
            "default_pool": {
                "open": 2,
                "queued": 2,
                "total": 5,
                "running": 1,
                "scheduled": expected_scheduled,
                "deferred": 0,
            }
        }

    def _make_deferred_pool_fixture(self, dag_maker, session):
        """Two user pools with deferred task instances: ``counts_deferred`` includes them, ``ignores_deferred`` not."""
        session.add_all(
            [
                Pool(pool="counts_deferred", slots=10, include_deferred=True),
                Pool(pool="ignores_deferred", slots=10, include_deferred=False),
            ]
        )
        with dag_maker(dag_id="test_slots_stats_include_all_deferred", session=session):
            EmptyOperator(task_id="counts_running", pool="counts_deferred")
            EmptyOperator(task_id="counts_deferred_1", pool="counts_deferred", pool_slots=2)
            EmptyOperator(task_id="counts_deferred_2", pool="counts_deferred")
            EmptyOperator(task_id="ignores_running", pool="ignores_deferred")
            EmptyOperator(task_id="ignores_queued", pool="ignores_deferred")
            EmptyOperator(task_id="ignores_deferred_1", pool="ignores_deferred", pool_slots=3)
            EmptyOperator(task_id="ignores_deferred_2", pool="ignores_deferred")
        dr = dag_maker.create_dagrun(session=session)
        for ti in dr.get_task_instances(session=session):
            if ti.task_id.endswith("_running"):
                ti.state = State.RUNNING
            elif ti.task_id.endswith("_queued"):
                ti.state = State.QUEUED
            else:
                ti.state = State.DEFERRED
        session.flush()

    @pytest.mark.parametrize("lock_rows", [False, True])
    def test_slots_stats_counts_deferred_for_every_pool_by_default(self, lock_rows, dag_maker, session):
        self._make_deferred_pool_fixture(dag_maker, session)

        stats = Pool.slots_stats(lock_rows=lock_rows, session=session)

        assert stats["counts_deferred"] == {
            "open": 6,
            "queued": 0,
            "total": 10,
            "running": 1,
            "scheduled": 0,
            "deferred": 3,
        }
        assert stats["ignores_deferred"] == {
            "open": 8,
            "queued": 1,
            "total": 10,
            "running": 1,
            "scheduled": 0,
            "deferred": 4,
        }

    @pytest.mark.parametrize("pool_names", [None, ["counts_deferred", "ignores_deferred"]])
    def test_slots_stats_without_all_deferred_counts_only_pools_including_deferred(
        self, pool_names, dag_maker, session
    ):
        self._make_deferred_pool_fixture(dag_maker, session)

        with capture_orm_selects("task_instance") as statements:
            stats = Pool.slots_stats(
                include_all_deferred=False, pool_names=pool_names, lock_rows=True, session=session
            )

        assert len(statements) == 1
        # Deferred task instances are only read for the pool that includes them.
        assert (
            "task_instance.state = 'deferred' AND task_instance.pool IN ('counts_deferred')" in statements[0]
        )
        assert "'deferred'" not in statements[0].split(" OR ", 1)[0]
        assert stats["counts_deferred"] == {
            "open": 6,
            "queued": 0,
            "total": 10,
            "running": 1,
            "scheduled": 0,
            "deferred": 3,
        }
        assert stats["ignores_deferred"] == {
            "open": 8,
            "queued": 1,
            "total": 10,
            "running": 1,
            "scheduled": 0,
            "deferred": 0,
        }

    @pytest.mark.parametrize("include_all_deferred", [True, False])
    def test_slots_stats_without_all_deferred_skips_deferred_when_no_pool_includes_it(
        self, include_all_deferred, dag_maker, session
    ):
        set_default_pool_slots(5)
        with dag_maker(dag_id="test_slots_stats_no_pool_includes_deferred", session=session):
            EmptyOperator(task_id="running")
            EmptyOperator(task_id="queued", pool_slots=2)
            EmptyOperator(task_id="deferred")
        dr = dag_maker.create_dagrun(session=session)
        states = {"running": State.RUNNING, "queued": State.QUEUED, "deferred": State.DEFERRED}
        for ti in dr.get_task_instances(session=session):
            ti.state = states[ti.task_id]
        session.flush()

        with capture_orm_selects("task_instance") as statements:
            stats = Pool.slots_stats(include_all_deferred=include_all_deferred, session=session)

        assert len(statements) == 1
        if include_all_deferred:
            assert "'deferred'" in statements[0]
        else:
            assert "'deferred'" not in statements[0]
        assert stats == {
            "default_pool": {
                "open": 2,
                "queued": 2,
                "total": 5,
                "running": 1,
                "scheduled": 0,
                "deferred": 1 if include_all_deferred else 0,
            }
        }

    def test_slots_stats_without_all_deferred_when_every_pool_includes_deferred(self, dag_maker, session):
        session.execute(update(Pool).values(include_deferred=True))
        set_default_pool_slots(5)
        with dag_maker(dag_id="test_slots_stats_every_pool_includes_deferred", session=session):
            EmptyOperator(task_id="running")
            EmptyOperator(task_id="deferred", pool_slots=2)
        dr = dag_maker.create_dagrun(session=session)
        states = {"running": State.RUNNING, "deferred": State.DEFERRED}
        for ti in dr.get_task_instances(session=session):
            ti.state = states[ti.task_id]
        session.flush()

        stats = Pool.slots_stats(include_all_deferred=False, session=session)

        assert stats["default_pool"]["deferred"] == 2
        assert stats["default_pool"]["open"] == 2

    def test_slots_stats_without_all_deferred_pool_including_deferred_with_none_deferred(
        self, dag_maker, session
    ):
        session.add(Pool(pool="counts_deferred", slots=4, include_deferred=True))
        with dag_maker(dag_id="test_slots_stats_deferred_pool_without_deferred_tis", session=session):
            EmptyOperator(task_id="running", pool="counts_deferred")
        dr = dag_maker.create_dagrun(session=session)
        for ti in dr.get_task_instances(session=session):
            ti.state = State.RUNNING
        session.flush()

        stats = Pool.slots_stats(include_all_deferred=False, session=session)

        assert stats["counts_deferred"]["deferred"] == 0
        assert stats["counts_deferred"]["open"] == 3

    def test_get_pool(self):
        self.add_pools()
        pool = Pool.get_pool(pool_name=self.pools[0].pool)
        assert pool.pool == self.pools[0].pool

    def test_get_pool_non_existing(self):
        self.add_pools()
        assert not Pool.get_pool(pool_name="test")

    def test_get_pool_bad_name(self):
        for name in ("", "    "):
            assert not Pool.get_pool(pool_name=name)

    def test_get_pools(self):
        self.add_pools()
        pools = sorted(Pool.get_pools(), key=lambda p: p.pool)
        assert pools[0].pool == self.pools[0].pool
        assert pools[1].pool == self.pools[1].pool

    def test_default_team_pool_name(self):
        assert Pool.get_default_team_pool_name("team_a") == "default_pool_team_a"

    def test_create_pool(self, session):
        self.add_pools()
        pool = Pool.create_or_update_pool(name="foo", slots=5, description="", include_deferred=True)
        assert pool.pool == "foo"
        assert pool.slots == 5
        assert pool.description == ""
        assert pool.include_deferred is True
        assert session.scalar(select(func.count()).select_from(Pool)) == self.TOTAL_POOL_COUNT + 1

    def test_create_pool_existing(self, session):
        self.add_pools()
        pool = Pool.create_or_update_pool(
            name=self.pools[0].pool, slots=5, description="", include_deferred=False
        )
        assert pool.pool == self.pools[0].pool
        assert pool.slots == 5
        assert pool.description == ""
        assert pool.include_deferred is False
        assert session.scalar(select(func.count()).select_from(Pool)) == self.TOTAL_POOL_COUNT

    def test_delete_pool(self, session):
        self.add_pools()
        pool = Pool.delete_pool(name=self.pools[-1].pool)
        assert pool.pool == self.pools[-1].pool
        assert session.scalar(select(func.count()).select_from(Pool)) == self.TOTAL_POOL_COUNT - 1

    def test_delete_pool_non_existing(self):
        with pytest.raises(PoolNotFound, match="^Pool 'test' doesn't exist$"):
            Pool.delete_pool(name="test")

    def test_delete_default_pool_not_allowed(self):
        with pytest.raises(AirflowException, match="^default_pool cannot be deleted$"):
            Pool.delete_pool(Pool.DEFAULT_POOL_NAME)

    def test_get_name_to_team_name_mapping(self, testing_team: Team, session: Session):
        pool1 = Pool(pool="pool1", include_deferred=False, team_name=testing_team.name)
        pool2 = Pool(pool="pool2", include_deferred=False)
        session.add(pool1)
        session.add(pool2)
        session.flush()

        assert Pool.get_name_to_team_name_mapping(["pool1", "pool2"], session=session) == {
            "pool1": "testing",
            "pool2": None,
        }


@pytest.mark.parametrize(
    ("input_name", "expected_output"),
    [
        ("valid_name", "valid_name"),
        ("valid.name", "valid.name"),
        ("VALID-NAME", "VALID-NAME"),
        ("valid_name_123", "valid_name_123"),
        ("invalid name", "invalid_name"),
        ("invalid@name!", "invalid_name_"),
        ("invalid/name", "invalid_name"),
    ],
)
def test_normalize_pool_name_for_stats(input_name, expected_output, caplog):
    assert normalize_pool_name_for_stats(input_name) == expected_output
    if input_name != expected_output:
        assert f"Pool name '{input_name}' contains invalid characters" in caplog.text
