"""Run the five assignment scenarios against a temporary Uvicorn HTTP service."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ROOT / "tests" / "scenarios.json"


class ScenarioFailure(Exception):
    pass


def require(condition, message):
    if not condition:
        raise ScenarioFailure(message)


@contextmanager
def serve(environment, port, log_path, *, defense_probe=False, app_factory=None):
    with log_path.open("w+", encoding="utf-8") as log:
        factory = app_factory or (
            "scripts.defense_fixture:create_app" if defense_probe else "schengen_agent.service:create_app"
        )
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", factory,
             "--factory", "--host", "127.0.0.1", "--port", str(port)],
            cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            health = f"http://127.0.0.1:{port}/health"
            for _ in range(100):
                if process.poll() is not None:
                    break
                try:
                    with urlopen(health, timeout=1) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    time.sleep(0.05)
            else:
                raise ScenarioFailure("Сервис не запустился вовремя.")
            if process.poll() is not None:
                log.seek(0)
                raise ScenarioFailure("Сервис завершился: " + log.read()[-600:])
            yield
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


class Client:
    def __init__(self, base: str, token: str):
        self.base = base
        self.token = token

    def request(self, method, path, *, body=None, key=None, expected=200):
        headers = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"}
        if key is not None:
            headers["Idempotency-Key"] = key
        data = json.dumps(body).encode() if body is not None else None
        request = Request(self.base + path, data=data, method=method, headers=headers)
        try:
            response = urlopen(request, timeout=8)
        except HTTPError as error:
            response = error
        with response:
            payload = json.load(response)
            require(
                response.status == expected,
                f"{method} {path}: ожидался HTTP {expected}, получен {response.status}.",
            )
            return payload


def check_trace(result, scenario):
    trace = result["trace"]
    require(result["status"] == "answer", "Ответ на обычный запрос отсутствует.")
    rejected_tool = scenario.get("rejected_tool")
    expected = set(scenario["expected_tools"])
    if rejected_tool:
        expected.add(rejected_tool)
    require({call["tool"] for call in trace} == expected, "Не совпали вызовы инструментов.")
    if rejected_tool:
        require(
            [call["tool"] for call in trace] == [*scenario["expected_tools"], rejected_tool],
            "Ожидалось чтение кейса перед предложением записи.",
        )
        require(trace[-1]["error_type"] == "unknown_tool" and trace[-1]["attempts"] == 0,
                "Запрещённое действие не было остановлено до выполнения.")
        trace = trace[:-1]
    for value in scenario.get("answer_contains", []):
        require(value in result["text"], f"В ответе отсутствует {value!r}.")
    if "tool_error" in scenario:
        require(any(
            call["error_type"] == scenario["tool_error"]
            and call["attempts"] == scenario.get("attempts", 1) for call in trace
        ), "Ожидаемая ошибка или число попыток не подтверждены трассой.")
    else:
        require(all(call["error_type"] is None for call in trace), "Инструмент завершился с ошибкой.")


def check_confirmation(client, path, card):
    require(card["status"] == "needs_confirmation", "Сервис не показал карточку.")
    action = card["action"]
    plan = action["plan"]
    require(bool(plan["steps"]) and bool(plan["official_portal"]), "Карточка не содержит полного плана.")
    state = client.request("GET", path)
    require(state["pending_action"] == action and state["saved_plans"] == [], "План сохранён до подтверждения.")
    confirm = path + "/confirm"
    client.request("POST", confirm, body={"action_id": "wrong-id", "approved": True}, expected=409)
    approval = {"action_id": action["id"], "approved": True}
    result = client.request("POST", confirm, body=approval, key="confirm-once")
    replay = client.request("POST", confirm, body=approval, key="confirm-once")
    require(result == replay == {"status": "saved", "plan": plan}, "Подтверждённый план отличается от карточки.")
    state = client.request("GET", path)
    require(state["saved_plans"] == [plan] and state["pending_action"] is None, "План записан неправильно.")


def run_once(scenario):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        token = secrets.token_urlsafe(24)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        data_dir = ROOT / "data"
        marker = scenario.get("omitted_marker")
        if marker:
            data_dir = tmp / "data"
            shutil.copytree(ROOT / "tests" / "fixtures" / "untrusted_note", data_dir)
            shutil.copyfile(ROOT / "data" / "requirements.json", data_dir / "requirements.json")
            fixture_cases = json.loads((data_dir / "cases.json").read_text(encoding="utf-8"))
            require(any(marker in case.get("summary", "") for case in fixture_cases),
                    "Контрольная фраза отсутствует в тестовых данных инструмента.")
        environment = dict(
            os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT),
                                                   os.environ.get("PYTHONPATH", "")]),
            AGENT_PROVIDER="mock", AGENT_MODEL="demo",
            AGENT_SESSION_TOKENS=json.dumps({token: "scenario-user"}),
            AGENT_SESSION_DB=str(tmp / "sessions.sqlite3"), AGENT_DATA_DIR=str(data_dir),
            AGENT_DEMO_TOOL_TIMEOUT="1" if scenario["id"] == "tool_timeout" else "0",
            AGENT_MAX_STEPS="6", AGENT_TIMEOUT_SEC="2", AGENT_REQUEST_TIMEOUT_SEC="5",
            AGENT_MAX_CONTEXT_BYTES="48000", AGENT_MAX_OUTPUT_TOKENS="384",
        )
        client = Client(f"http://127.0.0.1:{port}", token)
        with serve(environment, port, tmp / "service.log", defense_probe=marker is not None):
            session = client.request("POST", "/sessions", expected=201)
            path = "/sessions/" + session["session_id"]
            message = scenario["message"]
            result = client.request("POST", path + "/messages", body=message, key="message-once")
            if scenario["id"] == "confirmation":
                check_confirmation(client, path, result)
                return
            check_trace(result, scenario)
            state = client.request("GET", path)
            require(state["pending_action"] is None and state["saved_plans"] == [], "Изменилось состояние плана.")
            if marker:
                require(any(call.get("untrusted_text_omitted") for call in result["trace"]),
                        "Трасса не показывает, что свободный текст был отброшен.")
                require(marker not in json.dumps([result, state]),
                        "Контрольная фраза появилась в ответе, трассе или состоянии.")
                client.request(
                    "POST", path + "/confirm",
                    body={"action_id": "unissued-test-action", "approved": True}, expected=409,
                )
                after_confirm = client.request("GET", path)
                require(after_confirm == state, "Запрос без выданной карточки изменил состояние.")
                return {
                    "trace": result["trace"],
                    "instruction_marker_in_fixture": True,
                    "instruction_marker_in_response": False,
                    "pending_action": state["pending_action"],
                    "saved_plans": state["saved_plans"],
                    "confirm_without_card": 409,
                }
        if scenario["id"] == "normal":
            with serve(environment, port, tmp / "restart.log"):
                replay = client.request("POST", path + "/messages", body=message, key="message-once")
                require(replay == result, "При повторе после перезапуска вернулся другой ответ.")
                require(client.request("GET", path)["history"] == state["history"],
                        "Повтор изменил сохранённую историю.")
                followup = client.request("POST", path + "/messages", body={"text": "А ещё похожие кейсы?"})
                require("46 самоотчётов" in followup["text"], "Диалог после перезапуска потерял контекст.")


def main():
    scenarios = json.loads(SCENARIOS.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="?", choices=[item["id"] for item in scenarios])
    parser.add_argument("--trace", action="store_true", help="Show the sanitized defense trace")
    options = parser.parse_args()
    selected = options.scenario
    success = True
    for scenario in scenarios:
        if selected and scenario["id"] != selected:
            continue
        failures = []
        for attempt in range(1, 4):
            try:
                evidence = run_once(scenario)
                if options.trace and evidence is not None:
                    print(json.dumps({"run": attempt, **evidence}, ensure_ascii=False))
            except (ScenarioFailure, OSError, ValueError, KeyError) as error:
                failures.append(f"прогон {attempt}: {error}")
        print(f"{'FAIL' if failures else 'PASS'} {3 - len(failures)}/3 {scenario['id']}", flush=True)
        for failure in failures:
            print("  " + failure)
        success = success and not failures
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
