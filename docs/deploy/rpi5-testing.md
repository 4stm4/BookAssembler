# Сборка и тесты на rpi5

Docker-сборку и интеграционные проверки выполняем на `ssh rpi5`.
Рабочая копия — `~/BookAssembler`; она доставляется через `rsync`,
не через `git pull`. IP из старых инструкций может быть неактуальным:
используем настроенный SSH-алиас.

## Доставить необходимые файлы

Из корня локального репозитория сначала проверить различия:

```sh
rsync -nrz --itemize-changes \
  --exclude='__pycache__' --exclude='*.pyc' \
  src/ rpi5:BookAssembler/src/
```

После проверки доставить изменённый код, Docker-файлы и данные тестов.
В командах нет `--delete`: существующие данные стенда не удаляются.

```sh
rsync -rz --exclude='__pycache__' --exclude='*.pyc' \
  src/ rpi5:BookAssembler/src/
rsync -rz Dockerfile .dockerignore docker-compose.test.yml \
  requirements.txt requirements-dev.txt tex-packages.txt \
  package.json package-lock.json tsconfig.json vite.config.ts index.html server.ts \
  rpi5:BookAssembler/
rsync -rz --exclude='__pycache__' --exclude='*.pyc' \
  tests/ rpi5:BookAssembler/tests/
rsync -rz benchmark/ rpi5:BookAssembler/benchmark/
rsync -rz skills/ rpi5:BookAssembler/skills/
rsync -rz bin/ rpi5:BookAssembler/bin/
ssh rpi5 'mkdir -p ~/BookAssembler/plugins ~/BookAssembler/colab/kaggle-runner'
rsync -rz plugins/.gitkeep rpi5:BookAssembler/plugins/
rsync -rz colab/kaggle-runner/runner.ipynb \
  rpi5:BookAssembler/colab/kaggle-runner/
```

PDF-файлы fixtures нужны в test image, даже если они исключены локальным
`.gitignore`: `rsync` в этих командах не использует git ignore rules.
Пакеты `plugins/` доставлять отдельно, проверяя подписи и доверенные ключи;
не перезаписывать локальные ключи стенда тестовыми ключами.

## Собрать и проверить Linux test image

`docker-compose.test.yml` — самостоятельный Compose-проект. Он собирает
Dockerfile target `test`, наследующий runtime с Python 3.13 и тем же XeLaTeX.
Обычная сборка `kae` по умолчанию остаётся на target `production`.
Frontend typecheck и build выполняются при сборке обоих образов.

Test service не публикует порты, не читает `.env`, не монтирует рабочие данные
и не подключается к сети. Отчёты сохраняются в локальном для стенда,
игнорируемом git каталоге `.scratchpad/test-reports/`.
Работающий `kae-engine` не останавливается. Сборка всё же использует CPU,
память и диск rpi5: перед ней проверить ресурсы и текущие задания.

```sh
ssh rpi5 'cd ~/BookAssembler && \
  docker compose ps && \
  free -h && df -h / /data && \
  curl -fsS --max-time 8 http://127.0.0.1:8000/api/v1/documents'

ssh rpi5 'cd ~/BookAssembler && \
  mkdir -p .scratchpad/test-reports && \
  docker compose -f docker-compose.test.yml config --quiet && \
  docker compose -f docker-compose.test.yml build kae-test'

ssh rpi5 'cd ~/BookAssembler && \
  docker compose -f docker-compose.test.yml run --rm --no-deps kae-test'
```

Последняя команда по умолчанию выполняет весь unit/contract набор, включая
Linux sandbox-тесты; exit code pytest передаётся через Docker и SSH.
Для адресной проверки плагинов:

```sh
ssh rpi5 'cd ~/BookAssembler && \
  docker compose -f docker-compose.test.yml run --rm --no-deps kae-test \
  python -m pytest tests/unit/test_plugin_sandbox.py \
  tests/unit/test_plugin_pipeline.py tests/unit/test_plugin_package_integrity.py \
  -q --asyncio-mode=auto --junitxml=/reports/plugins.xml'
```

E2E запускаются отдельно и последовательно, чтобы не умножать расход памяти
на 3-ГБ стенде:

```sh
ssh rpi5 'cd ~/BookAssembler && \
  docker compose -f docker-compose.test.yml run --rm --no-deps kae-test \
  python -m pytest tests/e2e tests/test_page_assembler.py \
  -q -rs --asyncio-mode=auto --junitxml=/reports/e2e.xml'
```

Проверить, что e2e не пропущены из-за отсутствующего инструментария
(это та же проверка, что в CI):

```sh
ssh rpi5 'cd ~/BookAssembler && \
  docker compose -f docker-compose.test.yml run --rm --no-deps kae-test \
  python -c '\''import sys, xml.etree.ElementTree as E; r=E.parse("/reports/e2e.xml").getroot(); s=[(c.get("classname"), c.get("name"), k.get("message")) for c in r.iter("testcase") for k in c.findall("skipped")]; print("Skipped e2e:", s); sys.exit(bool(s))'\'''
```

## Собрать и обновить рабочий сервис

После успешных проверок снова убедиться, что нет активных `RUNNING` jobs.
Не использовать `docker compose down` для обновления одного сервиса.

```sh
ssh rpi5 'cd ~/BookAssembler && docker compose build kae'
ssh rpi5 'curl -fsS --max-time 8 http://127.0.0.1:8000/api/v1/documents'
# Только после проверки отсутствия активной обработки:
ssh rpi5 'cd ~/BookAssembler && docker compose up -d --no-deps kae'
ssh rpi5 'cd ~/BookAssembler && \
  docker compose ps && docker compose logs --tail=80 kae && \
  curl -fsS --max-time 8 http://127.0.0.1:8000/api/v1/documents && \
  curl -sS -o /dev/null -w "gateway status: %{http_code}\n" \
  --max-time 8 http://127.0.0.1:3000/'
```

При включённом логине gateway без credentials должен отвечать `401`.
Пароль не выводить в журнал и не вставлять в команду чата.
Затем проверить реальный импорт книги через штатный upload API, progress
до `stage: "done"` и результат, используя книгу из хранилища стенда. Unit/contract/e2e не заменяют этот прогон работающего API.

В `WORKLOG.local.md` сохранять время, revision/состав доставленных правок,
команды, exit codes, числа passed/failed/skipped и job ID живого прогона.
Секреты и полные документы туда не записывать.
