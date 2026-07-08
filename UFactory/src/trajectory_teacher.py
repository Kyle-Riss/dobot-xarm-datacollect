#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Trajectory teach & replay — xArm 펌웨어 내장 record/playback 기능 래퍼.

흐름:
  1. enter_teach_mode()      → 순응 모드, 사람이 손으로 팔을 직접 끌 수 있음
  2. start_record()          → 기록 시작
  3. (사람이 손으로 시범 동작 수행)
  4. stop_and_save(name)     → 기록 종료, 컨트롤러 박스에 저장, teach mode 종료
  5. play(name, ...)         → 저장된 궤적을 그대로 재생 (옵션: VLA 데이터 레코딩 병행)
"""

import json
import os
import threading
import time
from typing import Optional, List, Dict, Any

TRAJ_FILE = os.path.join(os.path.dirname(__file__), "trajectories.json")


class TrajectoryTeacher:
    """사람이 손으로 가르친 동작을 기록/재생 (xArm 내장 trajectory record API)."""

    def __init__(self, robot):
        self.robot = robot
        self.trajectories: List[Dict[str, Any]] = []   # [{"name", "saved_at", "seconds"}]

        self._teaching      = False   # teach mode 진입 후 stop_and_save/cancel 전까지 True
        self._running       = False   # playback 진행 중
        self._log_cb         = None

        self.load()

    # ── Persistence ──────────────────────────────────────────────────────────

    def save(self):
        with open(TRAJ_FILE, "w", encoding="utf-8") as f:
            json.dump({"trajectories": self.trajectories}, f, indent=2, ensure_ascii=False)

    def load(self):
        if not os.path.exists(TRAJ_FILE):
            return
        try:
            with open(TRAJ_FILE, encoding="utf-8") as f:
                self.trajectories = json.load(f).get("trajectories", [])
        except Exception as e:
            self._log(f"load error: {e}")

    # ── Teach / Record ───────────────────────────────────────────────────────

    def enter_teach_mode(self) -> bool:
        ok = self.robot.teach_mode_enter()
        if ok:
            self._teaching = True
            self._log("Teach mode 진입 — 로봇을 손으로 직접 움직이세요")
        else:
            self._log("Teach mode 진입 실패")
        return ok

    def start_record(self) -> bool:
        if not self._teaching:
            self._log("먼저 Teach mode 진입 필요")
            return False
        code = self.robot.start_record_trajectory()
        if code == 0:
            self._log("기록 시작 — 손으로 로봇을 움직이세요")
            return True
        self._log(f"기록 시작 실패 (code={code})")
        return False

    def stop_and_save(self, name: str) -> bool:
        name = (name or "").strip()
        if not name:
            self._log("이름이 필요합니다")
            return False
        code = self.robot.stop_record_trajectory(filename=name)
        self.robot.teach_mode_exit()
        self._teaching = False
        if code != 0:
            self._log(f"저장 실패 (code={code})")
            return False
        seconds = self.robot.get_record_seconds()
        self.trajectories = [t for t in self.trajectories if t["name"] != name]
        self.trajectories.append({"name": name, "saved_at": time.time(), "seconds": seconds})
        self.save()
        self._log(f"궤적 저장됨: {name}" + (f" ({seconds:.1f}s)" if seconds is not None else ""))
        return True

    def cancel_record(self):
        self.robot.stop_record_trajectory(filename=None)   # filename=None → 저장 없이 폐기
        self.robot.teach_mode_exit()
        self._teaching = False
        self._log("기록 취소 (저장 안 함)")

    def delete(self, name: str) -> bool:
        self.robot.delete_trajectory(name)
        before = len(self.trajectories)
        self.trajectories = [t for t in self.trajectories if t["name"] != name]
        if len(self.trajectories) < before:
            self.save()
            self._log(f"삭제됨: {name}")
            return True
        return False

    # ── Play ─────────────────────────────────────────────────────────────────

    def play(self, name: str, rec_start_cb=None, rec_stop_cb=None,
              times: int = 1, double_speed: int = 1) -> bool:
        """저장된 궤적을 그대로 재생. rec_start_cb/rec_stop_cb 가 주어지면
        기존 데이터 수집 파이프라인(_start_recording/_stop_and_save)과 동일하게
        VLA 에피소드로 기록한다."""
        self._running = True
        try:
            code = self.robot.load_trajectory(name)
            if code != 0:
                self._log(f"불러오기 실패 (code={code})")
                if rec_stop_cb:
                    rec_stop_cb(False)
                return False

            if rec_start_cb:
                rec_start_cb()

            code = self.robot.playback_trajectory(
                name, times=times, wait=True, double_speed=double_speed
            )
            success = (code == 0)
            if not success:
                self._log(f"재생 실패 (code={code})")

            if rec_stop_cb:
                rec_stop_cb(success)
            return success
        except Exception as e:
            self._log(f"play error: {e}")
            if rec_stop_cb:
                rec_stop_cb(False)
            return False
        finally:
            self._running = False

    # ── Logging ───────────────────────────────────────────────────────────────

    def _log(self, msg: str):
        print(f"[TRAJ] {msg}")
        if self._log_cb:
            try:
                self._log_cb(msg)
            except Exception:
                pass

    @property
    def status(self) -> Dict:
        return {
            "teaching":     self._teaching,
            "running":      self._running,
            "trajectories": self.trajectories,
        }
