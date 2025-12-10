#!/usr/bin/env python3
"""
Скрипт для автоматической генерации Telegram-ботов на основе текстового описания.
Использует LangChain и OpenAI API с пятью цепочками: 
analysis -> tools_selection -> code_structure -> code_implementation -> review
"""

import os
import sys
import json
import re
import ast
import argparse
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage
from openai import OpenAI

# Загрузка переменных окружения из .env файла
load_dotenv()


def setup_logging():
    """Настройка системы логирования"""
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    
    # Маппинг строковых значений на уровни логирования
    level_map = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL
    }
    
    level = level_map.get(log_level, logging.INFO)
    
    # Настройка формата логирования
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.StreamHandler(sys.stderr)
        ]
    )
    
    return logging.getLogger(__name__)


def clean_markdown(text: str) -> str:
    """
    Очистка markdown разметки из текста
    
    Args:
        text: Текст с возможной markdown разметкой
        
    Returns:
        Очищенный текст
    """
    # Удаляем markdown блоки кода
    text = re.sub(r'```json\s*', '', text)
    text = re.sub(r'```python\s*', '', text)
    text = re.sub(r'```\s*', '', text)
    text = text.strip()
    return text


def parse_json_response(text: str, logger: logging.Logger) -> Dict[str, Any]:
    """
    Парсинг JSON из ответа LLM
    
    Args:
        text: Текст ответа
        logger: Логгер для записи ошибок
        
    Returns:
        Распарсенный JSON или пустой словарь при ошибке
    """
    try:
        cleaned = clean_markdown(text)
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        logger.error(f"Ошибка парсинга JSON: {e}")
        logger.debug(f"Ответ модели (первые 500 символов): {text[:500]}")
        return {}


class BotGenerator:
    """Генератор Telegram-ботов на основе описания"""
    
    def __init__(self, model_name: str = "gpt-4", temperature: float = 0.7):
        """
        Инициализация генератора
        
        Args:
            model_name: Название модели LLM
            temperature: Температура для генерации
        """
        self.logger = logging.getLogger(__name__)
        self.model_name = model_name
        self.temperature = temperature
        
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY не установлен в переменных окружения")
        
        self.logger.info(f"Инициализация BotGenerator с моделью: {model_name}, temperature: {temperature}")
        self.client = OpenAI(api_key=api_key)
        self.logger.debug("OpenAI клиент инициализирован успешно")
        
        # Инициализация LangChain компонентов
        self._setup_chains()
    
    def _setup_chains(self):
        """Настройка LangChain цепочек"""
        self.output_parser = StrOutputParser()
        self.logger.debug("LangChain цепочки настроены успешно")
    
    def _create_messages(self, system_prompt: str, user_prompt: str) -> List[BaseMessage]:
        """
        Создание списка сообщений для LangChain
        
        Args:
            system_prompt: Системный промпт
            user_prompt: Пользовательский промпт
            
        Returns:
            Список сообщений
        """
        messages: List[BaseMessage] = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=user_prompt))
        return messages
    
    def _call_llm_chain(self, prompt_template: ChatPromptTemplate, input_vars: Dict[str, Any]) -> str:
        """
        Вызов LLM через LangChain цепочку
        
        Args:
            prompt_template: Шаблон промпта LangChain
            input_vars: Переменные для подстановки в промпт
            
        Returns:
            Ответ модели
        """
        try:
            # Создаем цепочку: промпт -> LLM -> парсер
            chain = prompt_template | RunnableLambda(
                lambda x: self._invoke_openai(x.to_messages())
            ) | self.output_parser
            
            result = chain.invoke(input_vars)
            return result
        except Exception as e:
            self.logger.error(f"Ошибка при вызове LangChain цепочки: {e}", exc_info=True)
            raise
    
    def _invoke_openai(self, messages: List[BaseMessage]) -> AIMessage:
        """
        Вызов OpenAI API через LangChain сообщения
        
        Args:
            messages: Список сообщений LangChain
            
        Returns:
            Ответ от модели как AIMessage
        """
        # Конвертируем LangChain сообщения в формат OpenAI
        openai_messages = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                openai_messages.append({"role": "system", "content": msg.content})
            elif isinstance(msg, HumanMessage):
                openai_messages.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                openai_messages.append({"role": "assistant", "content": msg.content})
        
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=openai_messages,
            temperature=self.temperature
        )
        
        return AIMessage(content=response.choices[0].message.content)
    
    def analyze_task(self, description: str) -> Dict[str, Any]:
        """
        Анализ задания и создание структуры
        
        Args:
            description: Текстовое описание бота
            
        Returns:
            Словарь со структурой бота
        """
        self.logger.info("=" * 60)
        self.logger.info("ЭТАП 1: АНАЛИЗ ЗАДАНИЯ")
        self.logger.info("=" * 60)
        self.logger.info(f"Модель: {self.model_name}, Temperature: {self.temperature}")
        self.logger.debug(f"Длина описания: {len(description)} символов")
        self.logger.debug(f"Описание: {description[:100]}..." if len(description) > 100 else f"Описание: {description}")
        
        # Создание промпта через ChatPromptTemplate
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", "Ты - эксперт по анализу требований для Telegram-ботов."),
            ("user", """Проанализируй следующее техническое описание бота и создай структурированный план:

ОПИСАНИЕ БОТА:
{description}

Верни JSON со следующей структурой:
{{
    "commands": ["список", "команд", "бота"],
    "handlers": [
        {{
            "type": "command/text/callback",
            "name": "название_обработчика",
            "description": "что делает"
        }}
    ],
    "response_format": "текст/фото/видео/документ/кнопки",
    "database_needed": true/false,
    "database_type": "sqlite/postgres/none",
    "additional_dependencies": ["список", "дополнительных", "библиотек"],
    "features": ["список", "ключевых", "функций"]
}}

Отвечай ТОЛЬКО валидным JSON, без дополнительных комментариев.""")
        ])
        
        start_time = time.time()
        self.logger.info("Отправка запроса в LLM для анализа...")
        
        try:
            result = self._call_llm_chain(prompt_template, {"description": description})
            elapsed_time = time.time() - start_time
            self.logger.info(f"Ответ получен за {elapsed_time:.2f} секунд")
            self.logger.debug(f"Размер ответа: {len(result)} символов")
            
            # Парсинг JSON
            structure = parse_json_response(result, self.logger)
            
            if not structure:
                self.logger.warning("Используется базовая структура по умолчанию")
                return {
                    "commands": ["/start"],
                    "handlers": [{"type": "command", "name": "start", "description": "Приветствие"}],
                    "response_format": "текст",
                    "database_needed": False,
                    "database_type": "none",
                    "additional_dependencies": [],
                    "features": ["базовая функциональность"]
                }
            
            # Логирование результатов анализа
            commands_count = len(structure.get('commands', []))
            handlers_count = len(structure.get('handlers', []))
            db_needed = structure.get('database_needed', False)
            deps_count = len(structure.get('additional_dependencies', []))
            
            self.logger.info(f"✓ Анализ завершен успешно")
            self.logger.info(f"  Команд обнаружено: {commands_count}")
            self.logger.info(f"  Обработчиков: {handlers_count}")
            self.logger.info(f"  База данных: {'требуется' if db_needed else 'не требуется'}")
            if db_needed:
                self.logger.info(f"  Тип БД: {structure.get('database_type', 'не указан')}")
            self.logger.info(f"  Доп. зависимости: {deps_count}")
            self.logger.debug(f"  Формат ответа: {structure.get('response_format', 'не указан')}")
            self.logger.debug(f"  Функции: {', '.join(structure.get('features', []))}")
            
            return structure
            
        except Exception as e:
            elapsed_time = time.time() - start_time
            self.logger.error(f"Ошибка при анализе задания: {e}", exc_info=True)
            self.logger.warning("Используется базовая структура по умолчанию")
            return {
                "commands": ["/start"],
                "handlers": [{"type": "command", "name": "start", "description": "Приветствие"}],
                "response_format": "текст",
                "database_needed": False,
                "database_type": "none",
                "additional_dependencies": [],
                "features": ["базовая функциональность"]
            }
    
    def select_tools(self, analysis: Dict[str, Any], description: str) -> Dict[str, Any]:
        """
        Подбор инструментов и библиотек для генерации бота
        
        Args:
            analysis: Результат анализа задания
            description: Исходное описание бота
            
        Returns:
            Словарь с подобранными инструментами и библиотеками
        """
        self.logger.info("=" * 60)
        self.logger.info("ЭТАП 2: ПОДБОР ИНСТРУМЕНТОВ")
        self.logger.info("=" * 60)
        self.logger.info(f"Модель: {self.model_name}, Temperature: {self.temperature}")
        
        analysis_str = json.dumps(analysis, ensure_ascii=False, indent=2)
        self.logger.debug(f"Размер анализа для передачи: {len(analysis_str)} символов")
        
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", "Ты - эксперт по подбору инструментов и библиотек для разработки Telegram-ботов."),
            ("user", """На основе анализа задания и требований, подбери оптимальный набор инструментов и библиотек:

АНАЛИЗ ЗАДАНИЯ:
{analysis}

ОПИСАНИЕ БОТА:
{description}

Верни JSON со следующей структурой:
{{
    "core_libraries": ["aiogram", "aiosqlite", ...],
    "additional_libraries": ["requests", "aiohttp", ...],
    "database_tools": ["aiosqlite", "sqlalchemy", "none"],
    "api_tools": ["requests", "aiohttp", "httpx", "none"],
    "file_handling": ["aiofiles", "pathlib", "none"],
    "utilities": ["python-dotenv", "logging", ...],
    "recommended_patterns": ["FSM", "middleware", "handlers", ...],
    "architecture_style": "monolithic/modular/layered",
    "justification": "краткое обоснование выбора инструментов"
}}

Отвечай ТОЛЬКО валидным JSON, без дополнительных комментариев.""")
        ])
        
        start_time = time.time()
        self.logger.info("Отправка запроса в LLM для подбора инструментов...")
        
        try:
            result = self._call_llm_chain(
                prompt_template,
                {
                    "analysis": analysis_str,
                    "description": description
                }
            )
            elapsed_time = time.time() - start_time
            self.logger.info(f"Ответ получен за {elapsed_time:.2f} секунд")
            self.logger.debug(f"Размер ответа: {len(result)} символов")
            
            tools = parse_json_response(result, self.logger)
            
            if not tools:
                self.logger.warning("Используется базовый набор инструментов по умолчанию")
                return {
                    "core_libraries": ["aiogram"],
                    "additional_libraries": [],
                    "database_tools": ["none"],
                    "api_tools": ["none"],
                    "file_handling": ["none"],
                    "utilities": ["python-dotenv", "logging"],
                    "recommended_patterns": ["handlers"],
                    "architecture_style": "monolithic",
                    "justification": "Базовый набор для простого бота"
                }
            
            # Логирование результатов подбора инструментов
            core_count = len(tools.get('core_libraries', []))
            additional_count = len(tools.get('additional_libraries', []))
            utilities_count = len(tools.get('utilities', []))
            patterns_count = len(tools.get('recommended_patterns', []))
            
            self.logger.info(f"✓ Подбор инструментов завершен успешно")
            self.logger.info(f"  Основных библиотек: {core_count}")
            self.logger.info(f"  Дополнительных библиотек: {additional_count}")
            self.logger.info(f"  Утилит: {utilities_count}")
            self.logger.info(f"  Рекомендуемых паттернов: {patterns_count}")
            self.logger.info(f"  Архитектурный стиль: {tools.get('architecture_style', 'не указан')}")
            self.logger.debug(f"  Обоснование: {tools.get('justification', 'не указано')}")
            self.logger.debug(f"  БД инструменты: {', '.join(tools.get('database_tools', []))}")
            self.logger.debug(f"  API инструменты: {', '.join(tools.get('api_tools', []))}")
            
            return tools
            
        except Exception as e:
            elapsed_time = time.time() - start_time
            self.logger.error(f"Ошибка при подборе инструментов: {e}", exc_info=True)
            self.logger.warning("Используется базовый набор инструментов по умолчанию")
            return {
                "core_libraries": ["aiogram"],
                "additional_libraries": [],
                "database_tools": ["none"],
                "api_tools": ["none"],
                "file_handling": ["none"],
                "utilities": ["python-dotenv", "logging"],
                "recommended_patterns": ["handlers"],
                "architecture_style": "monolithic",
                "justification": "Базовый набор для простого бота"
            }
    
    def create_code_structure(self, analysis: Dict[str, Any], tools: Dict[str, Any]) -> Dict[str, Any]:
        """
        Создание детальной структуры кода бота
        
        Args:
            analysis: Результат анализа задания
            tools: Подобранные инструменты
            
        Returns:
            Детальная структура кода
        """
        self.logger.info("=" * 60)
        self.logger.info("ЭТАП 3: СОЗДАНИЕ СТРУКТУРЫ КОДА")
        self.logger.info("=" * 60)
        self.logger.info(f"Модель: {self.model_name}, Temperature: {self.temperature}")
        
        analysis_str = json.dumps(analysis, ensure_ascii=False, indent=2)
        tools_str = json.dumps(tools, ensure_ascii=False, indent=2)
        self.logger.debug(f"Размер анализа: {len(analysis_str)} символов")
        self.logger.debug(f"Размер инструментов: {len(tools_str)} символов")
        
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", "Ты - эксперт по проектированию архитектуры Telegram-ботов."),
            ("user", """На основе анализа задания и подобранных инструментов создай детальную структуру кода:

АНАЛИЗ ЗАДАНИЯ:
{analysis}

ПОДОБРАННЫЕ ИНСТРУМЕНТЫ:
{tools}

Верни JSON со следующей структурой:
{{
    "imports": {{
        "standard": ["os", "sys", "logging", ...],
        "third_party": ["aiogram", "aiosqlite", ...],
        "custom": []
    }},
    "classes": [
        {{
            "name": "ClassName",
            "purpose": "назначение класса",
            "methods": ["method1", "method2"],
            "attributes": ["attr1", "attr2"]
        }}
    ],
    "functions": [
        {{
            "name": "function_name",
            "purpose": "назначение функции",
            "async": true/false,
            "parameters": ["param1", "param2"]
        }}
    ],
    "handlers": [
        {{
            "type": "command/text/callback",
            "name": "handler_name",
            "command": "/command",
            "description": "что делает обработчик",
            "dependencies": ["function1", "class1"]
        }}
    ],
    "database_schema": {{
        "tables": [
            {{
                "name": "table_name",
                "columns": ["id", "name", "created_at"]
            }}
        ]
    }},
    "file_structure": [
        "main.py",
        "handlers/",
        "utils.py"
    ],
    "entry_point": "main.py"
}}

Отвечай ТОЛЬКО валидным JSON, без дополнительных комментариев.""")
        ])
        
        start_time = time.time()
        self.logger.info("Отправка запроса в LLM для создания структуры кода...")
        
        try:
            result = self._call_llm_chain(
                prompt_template,
                {
                    "analysis": analysis_str,
                    "tools": tools_str
                }
            )
            elapsed_time = time.time() - start_time
            self.logger.info(f"Ответ получен за {elapsed_time:.2f} секунд")
            self.logger.debug(f"Размер ответа: {len(result)} символов")
            
            code_structure = parse_json_response(result, self.logger)
            
            if not code_structure:
                self.logger.warning("Используется базовая структура по умолчанию")
                return {
                    "imports": {
                        "standard": ["os", "logging"],
                        "third_party": ["aiogram"],
                        "custom": []
                    },
                    "classes": [],
                    "functions": [
                        {
                            "name": "main",
                            "purpose": "точка входа",
                            "async": True,
                            "parameters": []
                        }
                    ],
                    "handlers": [
                        {
                            "type": "command",
                            "name": "start_handler",
                            "command": "/start",
                            "description": "обработчик команды /start",
                            "dependencies": []
                        }
                    ],
                    "database_schema": {"tables": []},
                    "file_structure": ["bot.py"],
                    "entry_point": "bot.py"
                }
            
            # Логирование результатов создания структуры
            classes_count = len(code_structure.get('classes', []))
            functions_count = len(code_structure.get('functions', []))
            handlers_count = len(code_structure.get('handlers', []))
            imports_count = len(code_structure.get('imports', {}).get('standard', [])) + \
                           len(code_structure.get('imports', {}).get('third_party', []))
            
            self.logger.info(f"✓ Создание структуры кода завершено успешно")
            self.logger.info(f"  Классов: {classes_count}")
            self.logger.info(f"  Функций: {functions_count}")
            self.logger.info(f"  Обработчиков: {handlers_count}")
            self.logger.info(f"  Импортов: {imports_count}")
            self.logger.info(f"  Точка входа: {code_structure.get('entry_point', 'не указана')}")
            if code_structure.get('database_schema', {}).get('tables'):
                tables_count = len(code_structure['database_schema']['tables'])
                self.logger.info(f"  Таблиц БД: {tables_count}")
            self.logger.debug(f"  Структура файлов: {', '.join(code_structure.get('file_structure', []))}")
            
            return code_structure
            
        except Exception as e:
            elapsed_time = time.time() - start_time
            self.logger.error(f"Ошибка при создании структуры кода: {e}", exc_info=True)
            self.logger.warning("Используется базовая структура по умолчанию")
            return {
                "imports": {
                    "standard": ["os", "logging"],
                    "third_party": ["aiogram"],
                    "custom": []
                },
                "classes": [],
                "functions": [
                    {
                        "name": "main",
                        "purpose": "точка входа",
                        "async": True,
                        "parameters": []
                    }
                ],
                "handlers": [
                    {
                        "type": "command",
                        "name": "start_handler",
                        "command": "/start",
                        "description": "обработчик команды /start",
                        "dependencies": []
                    }
                ],
                "database_schema": {"tables": []},
                "file_structure": ["bot.py"],
                "entry_point": "bot.py"
            }
    
    def generate_code(self, analysis: Dict[str, Any], tools: Dict[str, Any], code_structure: Dict[str, Any]) -> str:
        """
        Реализация кода бота на основе структуры
        
        Args:
            analysis: Результат анализа задания
            tools: Подобранные инструменты
            code_structure: Детальная структура кода
            
        Returns:
            Сгенерированный код
        """
        self.logger.info("=" * 60)
        self.logger.info("ЭТАП 4: РЕАЛИЗАЦИЯ КОДА")
        self.logger.info("=" * 60)
        self.logger.info(f"Модель: {self.model_name}, Temperature: {self.temperature}")
        
        analysis_str = json.dumps(analysis, ensure_ascii=False, indent=2)
        tools_str = json.dumps(tools, ensure_ascii=False, indent=2)
        structure_str = json.dumps(code_structure, ensure_ascii=False, indent=2)
        
        total_size = len(analysis_str) + len(tools_str) + len(structure_str)
        self.logger.debug(f"Общий размер данных для передачи: {total_size} символов")
        self.logger.debug(f"  Анализ: {len(analysis_str)} символов")
        self.logger.debug(f"  Инструменты: {len(tools_str)} символов")
        self.logger.debug(f"  Структура: {len(structure_str)} символов")
        
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", "Ты - эксперт по разработке Telegram-ботов на aiogram 3.x."),
            ("user", """На основе анализа задания, подобранных инструментов и структуры кода создай ПОЛНЫЙ рабочий код Telegram-бота:

АНАЛИЗ ЗАДАНИЯ:
{analysis}

ПОДОБРАННЫЕ ИНСТРУМЕНТЫ:
{tools}

СТРУКТУРА КОДА:
{code_structure}

ТРЕБОВАНИЯ К КОДУ:
1. Использовать aiogram 3.x (версия 3.7.0+)
2. Все обработчики должны быть async def
3. Токен читается из переменной окружения BOT_TOKEN: os.getenv("BOT_TOKEN")
4. Код должен быть полностью рабочим, без заглушек
5. Строго следуй структуре кода из code_structure
6. Используй только инструменты из tools
7. Если нужна база данных, используй SQLite с aiosqlite
8. Добавь обработку ошибок, включая TelegramNetworkError и TelegramAPIError
9. Добавь логирование
10. Код должен запускаться командой: python bot.py

КРИТИЧЕСКИ ВАЖНЫЕ ТРЕБОВАНИЯ К ВЕРСИЯМ БИБЛИОТЕК:

- Pydantic 2.x:
  * BaseSettings импортируется из pydantic_settings: from pydantic_settings import BaseSettings
  * Используй field_validator вместо validator: @field_validator("field_name", mode="before") @classmethod
  * Используй model_config словарь вместо class Config: model_config = {{"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}}
  
- aiogram 3.x:
  * Для фильтрации текстовых сообщений используй F.text вместо Text()
  * Для фильтрации callback query используй F.data.startswith("prefix") вместо Text(startswith="prefix")
  * Импортируй F из aiogram: from aiogram import Bot, Dispatcher, types, F
  * Для parse_mode используй DefaultBotProperties: from aiogram.client.default import DefaultBotProperties
  * Создавай бота так: Bot(token=token, default=DefaultBotProperties(parse_mode="HTML"))
  
- Обработка ошибок:
  * Импортируй TelegramNetworkError: from aiogram.exceptions import TelegramAPIError, TelegramNetworkError
  * Обрабатывай сетевые ошибки в обработчиках через try-except (TelegramNetworkError, TelegramAPIError)

Верни ТОЛЬКО код Python, без markdown разметки, без объяснений.""")
        ])
        
        start_time = time.time()
        self.logger.info("Отправка запроса в LLM для реализации кода...")
        
        try:
            code = self._call_llm_chain(
                prompt_template,
                {
                    "analysis": analysis_str,
                    "tools": tools_str,
                    "code_structure": structure_str
                }
            )
            elapsed_time = time.time() - start_time
            self.logger.info(f"Код получен за {elapsed_time:.2f} секунд")
            self.logger.debug(f"Исходный размер ответа: {len(code)} символов")
            
            # Очистка markdown разметки через регулярные выражения
            code = clean_markdown(code)
            
            # Подсчет статистики кода
            lines_count = len(code.split('\n'))
            imports_count = len([line for line in code.split('\n') if line.strip().startswith('import') or line.strip().startswith('from')])
            async_functions = code.count('async def')
            classes_count = code.count('class ')
            
            self.logger.info(f"✓ Реализация кода завершена успешно")
            self.logger.info(f"  Размер кода: {len(code)} символов")
            self.logger.info(f"  Строк кода: {lines_count}")
            self.logger.info(f"  Импортов: {imports_count}")
            self.logger.info(f"  Классов: {classes_count}")
            self.logger.info(f"  Async функций: {async_functions}")
            
            return code
            
        except Exception as e:
            elapsed_time = time.time() - start_time
            self.logger.error(f"Ошибка при реализации кода: {e}", exc_info=True)
            raise
    
    def review_code(self, code: str) -> Tuple[bool, str]:
        """
        Проверка кода на ошибки
        
        Args:
            code: Код для проверки
            
        Returns:
            Кортеж (has_errors, fixed_code)
        """
        self.logger.info("=" * 60)
        self.logger.info("ЭТАП 5: ПРОВЕРКА КОДА")
        self.logger.info("=" * 60)
        self.logger.info(f"Модель: {self.model_name}, Temperature: {self.temperature}")
        self.logger.debug(f"Размер кода для проверки: {len(code)} символов")
        
        # Сначала проверяем синтаксис Python
        self.logger.debug("Проверка синтаксиса Python...")
        syntax_ok = True
        syntax_error = None
        try:
            ast.parse(code)
            self.logger.debug("✓ Синтаксис Python корректен")
        except SyntaxError as e:
            syntax_ok = False
            syntax_error = str(e)
            self.logger.warning(f"✗ Обнаружена синтаксическая ошибка: {e}")
            self.logger.debug(f"Детали ошибки: строка {e.lineno}, позиция {e.offset}")
        
        # Запрашиваем проверку у LLM
        prompt_template = ChatPromptTemplate.from_messages([
            ("system", "Ты - эксперт по проверке Python кода."),
            ("user", """Проверь следующий код Telegram-бота на наличие ошибок:

КОД:
{code}

Проверь:
1. Синтаксические ошибки
2. Корректность импортов
3. Правильность структуры запуска (if __name__ == "__main__")
4. Наличие всех необходимых компонентов для aiogram 3.x
5. Корректность использования async/await
6. Совместимость с Pydantic 2.x:
   - BaseSettings импортируется из pydantic_settings
   - Используется field_validator с @classmethod и mode="before"
   - Используется model_config вместо class Config
   - В model_config есть "extra": "ignore"
7. Совместимость с aiogram 3.7.0+:
   - Используется F.text вместо Text() для фильтрации текста
   - Используется F.data.startswith() вместо Text(startswith=) для callback query
   - Используется DefaultBotProperties для parse_mode
   - Bot создается с default=DefaultBotProperties(parse_mode="HTML")
8. Обработка сетевых ошибок:
   - Импортирован TelegramNetworkError
   - Обработчики обрабатывают TelegramNetworkError и TelegramAPIError

Верни JSON:
{{
    "has_errors": true/false,
    "errors": ["список", "ошибок"],
    "warnings": ["список", "предупреждений"],
    "fixed_code": "исправленный код (если были ошибки)"
}}

Если ошибок нет, верни код в поле fixed_code без изменений.""")
        ])
        
        start_time = time.time()
        self.logger.info("Отправка запроса в LLM для проверки кода...")
        
        try:
            review_result = self._call_llm_chain(prompt_template, {"code": code})
            elapsed_time = time.time() - start_time
            self.logger.info(f"Результат проверки получен за {elapsed_time:.2f} секунд")
            self.logger.debug(f"Размер ответа проверки: {len(review_result)} символов")
            
            review_data = parse_json_response(review_result, self.logger)
            
            if not review_data:
                self.logger.warning("Возвращается исходный код без изменений")
                return not syntax_ok, code
            
            has_errors = review_data.get("has_errors", False) or not syntax_ok
            fixed_code = review_data.get("fixed_code", code)
            
            errors_list = review_data.get("errors", [])
            warnings_list = review_data.get("warnings", [])
            
            # Логирование результатов проверки
            if syntax_error:
                errors_list.insert(0, f"Синтаксическая ошибка Python: {syntax_error}")
            
            if errors_list:
                self.logger.warning(f"✗ Обнаружено ошибок: {len(errors_list)}")
                for i, error in enumerate(errors_list, 1):
                    self.logger.warning(f"  {i}. {error}")
            else:
                self.logger.info("✓ Ошибок не обнаружено")
            
            if warnings_list:
                self.logger.info(f"⚠ Предупреждений: {len(warnings_list)}")
                for i, warning in enumerate(warnings_list, 1):
                    self.logger.info(f"  {i}. {warning}")
            
            # Статистика исправленного кода
            if has_errors and fixed_code != code:
                fixed_lines = len(fixed_code.split('\n'))
                fixed_size = len(fixed_code)
                self.logger.info(f"✓ Код исправлен")
                self.logger.debug(f"  Размер исправленного кода: {fixed_size} символов ({fixed_lines} строк)")
            elif not has_errors:
                self.logger.info("✓ Код проверен, исправлений не требуется")
            
            return has_errors, fixed_code
            
        except Exception as e:
            elapsed_time = time.time() - start_time
            self.logger.error(f"Ошибка при проверке кода: {e}", exc_info=True)
            self.logger.warning("Возвращается исходный код без изменений")
            return not syntax_ok, code
    
    def generate_bot(self, description: str, output_file: str = "bot.py") -> str:
        """
        Полный цикл генерации бота
        
        Args:
            description: Описание бота
            output_file: Имя выходного файла
            
        Returns:
            Путь к созданному файлу
        """
        total_start_time = time.time()
        self.logger.info("=" * 60)
        self.logger.info("НАЧАЛО ГЕНЕРАЦИИ БОТА")
        self.logger.info("=" * 60)
        
        # Использование pathlib.Path для работы с путями
        output_path = Path(output_file)
        self.logger.info(f"Выходной файл: {output_path}")
        
        # Этап 1: Анализ задания
        analysis = self.analyze_task(description)
        
        # Этап 2: Подбор инструментов
        tools = self.select_tools(analysis, description)
        
        # Этап 3: Создание структуры кода
        code_structure = self.create_code_structure(analysis, tools)
        
        # Этап 4: Реализация кода
        code = self.generate_code(analysis, tools, code_structure)
        
        # Этап 5: Проверка кода
        has_errors, final_code = self.review_code(code)
        
        # Этап 6: Сохранение файла
        self.logger.info("=" * 60)
        self.logger.info("ЭТАП 6: СОХРАНЕНИЕ ФАЙЛА")
        self.logger.info("=" * 60)
        
        try:
            save_start_time = time.time()
            self.logger.info(f"Сохранение кода в файл: {output_path}")
            
            # Использование pathlib для записи файла
            output_path.write_text(final_code, encoding="utf-8")
            
            save_time = time.time() - save_start_time
            file_size = output_path.stat().st_size
            
            self.logger.info(f"✓ Файл успешно сохранен")
            self.logger.info(f"  Размер файла: {file_size} байт")
            self.logger.debug(f"  Время записи: {save_time:.3f} секунд")
            
        except Exception as e:
            self.logger.error(f"Ошибка при сохранении файла: {e}", exc_info=True)
            raise
        
        # Итоговая статистика
        total_time = time.time() - total_start_time
        self.logger.info("=" * 60)
        self.logger.info("ГЕНЕРАЦИЯ ЗАВЕРШЕНА")
        self.logger.info("=" * 60)
        self.logger.info(f"Общее время выполнения: {total_time:.2f} секунд")
        self.logger.info(f"Файл бота: {output_path}")
        self.logger.info(f"Статус проверки: {'исправлен' if has_errors else 'без ошибок'}")
        
        return str(output_path)


def main():
    """Точка входа"""
    # Настройка логирования
    logger = setup_logging()
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    logger.info(f"Уровень логирования: {log_level}")
    
    # Использование argparse для парсинга аргументов
    parser = argparse.ArgumentParser(
        description="Генератор Telegram-ботов на основе текстового описания",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
  python script.py "Бот, который отправляет случайные мемы"
  python script.py "Бот для ведения списка задач" --output my_bot.py
  python script.py "Бот-калькулятор" --model gpt-3.5-turbo --temperature 0.5
        """
    )
    
    parser.add_argument(
        "description",
        type=str,
        help="Текстовое описание бота"
    )
    
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="bot.py",
        help="Имя выходного файла (по умолчанию: bot.py)"
    )
    
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="Модель OpenAI (по умолчанию из OPENAI_MODEL или gpt-4)"
    )
    
    parser.add_argument(
        "--temperature", "-t",
        type=float,
        default=None,
        help="Temperature для генерации (по умолчанию из OPENAI_TEMPERATURE или 0.7)"
    )
    
    args = parser.parse_args()
    
    description = args.description
    logger.debug(f"Получено описание бота: {len(description)} символов")
    
    # Проверка наличия API ключа
    if not os.getenv("OPENAI_API_KEY"):
        logger.critical("OPENAI_API_KEY не установлен")
        print("Ошибка: установите переменную окружения OPENAI_API_KEY", file=sys.stderr)
        print("Или создайте файл .env на основе .env.example", file=sys.stderr)
        sys.exit(1)
    
    logger.debug("OPENAI_API_KEY найден")
    
    # Определение модели из аргументов или переменной окружения
    model_name = args.model or os.getenv("OPENAI_MODEL", "gpt-4")
    temperature = args.temperature if args.temperature is not None else float(os.getenv("OPENAI_TEMPERATURE", "0.7"))
    
    logger.info(f"Используемая модель: {model_name}")
    logger.debug(f"Temperature: {temperature}")
    
    # Создание генератора
    try:
        generator = BotGenerator(model_name=model_name, temperature=temperature)
    except Exception as e:
        logger.critical(f"Ошибка инициализации генератора: {e}", exc_info=True)
        sys.exit(1)
    
    # Генерация бота
    try:
        output_file = generator.generate_bot(description, args.output)
        logger.info("=" * 60)
        logger.info("ИТОГОВАЯ ИНФОРМАЦИЯ")
        logger.info("=" * 60)
        logger.info(f"Файл бота создан: {output_file}")
        logger.info(f"Для запуска: python {output_file}")
        logger.info(f"Не забудьте установить BOT_TOKEN: set BOT_TOKEN=your_token")
    except Exception as e:
        logger.critical(f"Критическая ошибка при генерации бота: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
