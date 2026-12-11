#!/usr/bin/env bash
# Copy the tested local ZIP-based project to a fresh Git clone on branch dz-3.
# Intentionally does not commit or push: review the staged diff first.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE="$(cd "$SCRIPT_DIR/.." && pwd)"
TARGET="$(dirname "$SOURCE")/schengen-visa-agent-dz3"
REMOTE="https://github.com/dmamontova/schengen-visa-agent.git"

for command in git rsync; do
  command -v "$command" >/dev/null 2>&1 || { echo "Ошибка: не найден $command" >&2; exit 1; }
done

if [[ -e "$TARGET" ]]; then
  echo "Папка $TARGET уже существует. Не перезаписываем её." >&2
  echo "Проверьте её содержимое самостоятельно или выберите другое имя." >&2
  exit 1
fi

if [[ ! -f "$SOURCE/evals/scenarios.yaml" || ! -f "$SOURCE/scripts/run_evals.py" ]]; then
  echo 'Ошибка: вы не в папке актуального проекта с evals.' >&2
  exit 1
fi

if [[ ! -f "$SOURCE/reports/evals/gigachat-final-pro/results.json" || \
      ! -f "$SOURCE/reports/evals/gigachat-final-pro/eval_report.md" ]]; then
  echo 'Ошибка: в рабочем проекте отсутствует реальный итоговый results.json или eval_report.md.' >&2
  echo 'Не подменяем реальный прогон вручную составленным отчётом.' >&2
  exit 1
fi

echo 'Создаём отдельный клон main, не изменяя исходную папку...'
git clone --branch main --single-branch "$REMOTE" "$TARGET"
git -C "$TARGET" checkout -b dz-3

# Explicit allowlist of source folders; exclude local private files even if
# mistakenly placed inside a source directory.
RSYNC_EXCLUDES=(
  --exclude='.git/'
  --exclude='.venv/'
  --exclude='venv/'
  --exclude='.certs/'
  --exclude='.env'
  --exclude='.env.*'
  --exclude='__pycache__/'
  --exclude='*.pyc'
  --exclude='*.pem'
  --exclude='*.crt'
  --exclude='*.key'
  --exclude='*.p12'
  --exclude='*.pfx'
  --exclude='*.sqlite3*'
  --exclude='*.log'
  --exclude='.DS_Store'
)

for item in README.md .gitignore pyproject.toml .github data docs evals scripts src tests; do
  if [[ -e "$SOURCE/$item" ]]; then
    rsync -a "${RSYNC_EXCLUDES[@]}" "$SOURCE/$item" "$TARGET/"
  fi
done

# The public config TEMPLATE is copied explicitly; never copy the real .env.
rsync -a "$SOURCE/.env.example" "$TARGET/.env.example"

for run in mock-baseline gigachat-full gigachat-after-fix gigachat-final-pro; do
  if [[ -d "$SOURCE/reports/evals/$run" ]]; then
    mkdir -p "$TARGET/reports/evals"
    rsync -a "${RSYNC_EXCLUDES[@]}" "$SOURCE/reports/evals/$run" "$TARGET/reports/evals/"
  fi
done

# Make paths explicit so incidental .env or latest/ never sneak into the commit.
git -C "$TARGET" add -- README.md .gitignore .env.example pyproject.toml \
  .github data docs evals scripts src tests
for run in mock-baseline gigachat-full gigachat-after-fix gigachat-final-pro; do
  if [[ -d "$TARGET/reports/evals/$run" ]]; then
    git -C "$TARGET" add -- "reports/evals/$run"
  fi
done

if git -C "$TARGET" diff --cached --name-only | grep -E '(^|/)(\.env$|\.certs/|\.venv/|sessions\.sqlite3|.*\.(pem|key|crt|p12|pfx)$)'; then
  echo 'ОШИБКА: среди подготовленных файлов есть локальные настройки или сертификаты!' >&2
  exit 1
fi

printf '\nПодготовленная ветка: dz-3\nНовый каталог: %s\n\n' "$TARGET"
git -C "$TARGET" status --short
git -C "$TARGET" diff --cached --stat
printf '\nПроверьте дифф и отсутствие секретов перед коммитом.\n'
printf 'cd "%s"\n' "$TARGET"
printf 'git diff --cached -- README.md docs/evaluation.md docs/configuration.md docs/dz3-results.md\n'
printf 'git commit -m "Add HW3 evaluations, results and portable setup docs"\n'
printf 'git push -u origin dz-3\n'
