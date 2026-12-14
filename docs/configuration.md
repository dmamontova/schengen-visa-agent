# Локальная настройка проекта

Участникам команды **не нужен общий ключ или одинаковая абсолютная папка**. В GitHub хранится лишь `.env.example` с названиями переменных. Настоящие значения остаются у каждого на своём компьютере.

## Установка

Команды запускаем из корня репозитория, после `git clone`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,service,gigachat]'
test -f .env || cp .env.example .env
```

`.env` — локальный файл; `.env.example` — публичный шаблон. Не заменяйте шаблон реальным ключом и не отправляйте скриншоты с ключом. Для проверок без GigaChat достаточно настроек `mock` из шаблона.

## Новый ключ GigaChat

В личном `.env` измените эти строки (только одну пару `AGENT_PROVIDER`/`AGENT_MODEL`; не оставляйте несколько активных строк с теми же именами):

```dotenv
AGENT_PROVIDER=gigachat
AGENT_MODEL=GigaChat-2
AGENT_MAX_STEPS=6
AGENT_TIMEOUT_SEC=60
GIGACHAT_CREDENTIALS=your_private_auth_key
GIGACHAT_SCOPE=GIGACHAT_API_PERS
GIGACHAT_BASE_URL=https://api.giga.chat/v1
GIGACHAT_CA_BUNDLE_FILE=.certs/russian_trusted_root_ca_pem.crt
```

`GIGACHAT_CREDENTIALS` — личный ключ авторизации, полученный в кабинете GigaChat API. Он **не передаётся коллегам**. Для работы GigaChat-2 (агент) и GigaChat-2-Pro (судья) можно использовать один и тот же доступ с соответствующими разрешениями. Судья выбирается флагом `--judge-model`, а не отдельной переменной с новым ключом.

## Сертификат на macOS

При необходимости установите публичный **Russian Trusted Root CA** по [инструкции GigaChat](https://developers.sber.ru/docs/ru/gigachat/certificates). Рекомендуемый путь на каждом компьютере одинаковый **относительно проекта**:

```text
schengen-visa-agent/
  .env                      # личные настройки, не в Git
  .certs/
    russian_trusted_root_ca_pem.crt    # локальный сертификат, не в Git
```

Можно скачать его в корне проекта командой:

```bash
mkdir -p .certs
curl -fL 'https://gu-st.ru/content/lending/russian_trusted_root_ca_pem.crt' \
  -o .certs/russian_trusted_root_ca_pem.crt
openssl x509 -in .certs/russian_trusted_root_ca_pem.crt -noout -subject -dates
```

Проверьте, что это сертификат `Russian Trusted Root CA` и он ещё действителен. Если сертификат уже установлен системно и SDK доверяет ему, переменную `GIGACHAT_CA_BUNDLE_FILE` можно оставить неуказанной. Относительный путь `.certs/...` работает, **когда команды запускаются из корня репозитория**. Для запуска из другой папки укажите абсолютный путь **только в локальном `.env`**. TLS-проверку не отключаем.

```bash
python -m schengen_agent.diagnostics
```

Диагностика проверяет авторизацию, обычный текстовый запрос, передачу функций и вызов проектного инструмента без вывода ключа. Для проверки наличия сертификата можно выполнить:

```bash
python -c "import os; from pathlib import Path; from dotenv import load_dotenv; load_dotenv(); p=os.getenv('GIGACHAT_CA_BUNDLE_FILE', ''); print('Ключ задан:', bool(os.getenv('GIGACHAT_CREDENTIALS'))); print('Сертификат найден:', Path(p).is_file() if p else 'используется системное доверие')"
```

Не нужно выполнять `source .env`: Python загружает файл через `python-dotenv`. Это также позволяет избежать ошибок оболочки при специальных символах в ключе.

## HTTP-токены и SQLite

Для запуска веб-интерфейса и FastAPI из Swagger понадобится токен доступа к сессиям. Каждому участнику или тестовому пользователю назначается отдельный случайный токен:

```bash
python -c 'import secrets; print(secrets.token_urlsafe(32))'
```

Добавьте в личный `.env`, заменив заглушку на полученное значение:

```dotenv
AGENT_SESSION_TOKENS='{"paste_random_token_here":"demo-user"}'
AGENT_SESSION_DB=sessions.sqlite3
AGENT_REQUEST_TIMEOUT_SEC=30
AGENT_MAX_OUTPUT_TOKENS=384
AGENT_MAX_CONTEXT_BYTES=48000
```

После этого запустите:

```bash
python -m uvicorn schengen_agent.service:create_app --factory
```

Веб-интерфейс: `http://127.0.0.1:8000/`. Swagger: `http://127.0.0.1:8000/docs`. Если порт занят, добавьте `--port 8001` к команде запуска. В самостоятельных eval-прогонах скрипт создаёт временные тестовые токены и SQLite, поэтому `AGENT_SESSION_TOKENS` для него вручную настраивать не требуется.

## Перед коммитом

- Проверьте `git status --short`: **не должно быть** `.env`, `.certs/`, `sessions.sqlite3` и `.venv/`.
- `git check-ignore -v .env .certs/russian_trusted_root_ca_pem.crt` покажет правила исключений (если файлы существуют).
- Не публикуйте личные ключи, токены API или сертификаты вместе с локальными настройками. Публичный CA не является секретом, но добавлять его в репозиторий не нужно.
- Если ключ когда-либо попадал в коммит, исключения в `.gitignore` недостаточно: ключ надо отозвать/сменить и удалить из истории репозитория.
