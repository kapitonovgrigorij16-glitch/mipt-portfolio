
"""Учебный симулятор 8-битного процессора"""

from __future__ import annotations
import argparse
import re
import sys
from dataclasses import dataclass

MEM_SIZE = 256
DISPLAY_START = 0xE8
DISPLAY_END = 0xFF
STACK_START = 0xE7
REG_NAMES = ("A", "B", "C", "D")


class AssemblerError(Exception):
    pass


class CPUError(Exception):
    pass


@dataclass
class Instruction:
    op: str
    args: list[str]
    line: int
    source: str


def number(token: str) -> int:
    token = token.strip()
    if token.startswith("$"):
        return int(token[1:], 16)
    if token.lower().startswith("0x"):
        return int(token, 16)
    if token.lower().startswith("0b"):
        return int(token, 2)
    if token.startswith("'") and token.endswith("'") and len(token) >= 3:
        value = token[1:-1]
        if value.startswith("\\"):
            escapes = {"\\n": "\n", "\\r": "\r", "\\t": "\t", "\\0": "\0",
                       "\\\\": "\\", "\\'": "'"}
            if value in escapes:
                return ord(escapes[value])
        if len(value) == 1:
            return ord(value)
        raise ValueError("символьный литерал должен содержать один символ")
    return int(token, 10)


def split_args(text: str) -> list[str]:
    result, current = [], []
    quote = None
    depth = 0
    for ch in text:
        if quote:
            current.append(ch)
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            current.append(ch)
        elif ch == "[":
            depth += 1
            current.append(ch)
        elif ch == "]":
            depth -= 1
            current.append(ch)
        elif ch == "," and depth == 0:
            result.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    if current:
        result.append("".join(current).strip())
    return [x for x in result if x]


class Assembler:
    """Двухпроходный учебный ассемблер: код — список инструкций, DB — в RAM."""

    def assemble(self, source: str):
        self.code_labels: dict[str, int] = {}
        self.data_labels: dict[str, int] = {}
        self.data = bytearray(MEM_SIZE)
        self.instructions: list[Instruction] = []
        self.pending = []
        self._global_scope = ""
        data_cursor = 0

        
        for line_no, original in enumerate(source.splitlines(), 1):
            line = original.split(";", 1)[0].strip()
            if not line:
                continue

        
            if ":" in line:
                label, rest = line.split(":", 1)
                label = label.strip()
                if label.startswith("."):
                    if not hasattr(self, "_global_scope") or not self._global_scope:
                        raise AssemblerError(f"Строка {line_no}: локальная метка без глобальной метки")
                    full = self._global_scope + label
                else:
                    full = label
                    self._global_scope = label
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", full):
                    raise AssemblerError(f"Строка {line_no}: некорректная метка {label}")
                line = rest.strip()
                if not line:
                   
                    self.pending.append((line_no, "LABEL", [full], original))
                    continue
                self.pending.append((line_no, "LABEL", [full], original))

            if not line:
                continue
            parts = line.split(None, 1)
            op = parts[0].upper()
            argtext = parts[1].strip() if len(parts) > 1 else ""
            args = split_args(argtext)
           
            if op != "DB" and self._global_scope:
                args = [
                    self._global_scope + arg if arg.startswith(".") else arg
                    for arg in args
                ]

            if op == "DB":
                if not args:
                    raise AssemblerError(f"Строка {line_no}: DB требует данные")
              
                for arg in args:
                    values = self._db_values(arg, line_no)
                    if data_cursor + len(values) > DISPLAY_START:
                        raise AssemblerError("Данные DB пересекаются с областью дисплея/стека")
                    self.pending.append((line_no, "DATA", values, original))
                    data_cursor += len(values)
            else:
                self.pending.append((line_no, op, args, original))

        self.code_labels.clear()
        self.data_labels.clear()
        code_count = 0
        data_cursor = 0
        events = self.pending
        for idx, (line_no, op, args, original) in enumerate(events):
            if op == "LABEL":
                label = args[0]
                next_event = events[idx + 1] if idx + 1 < len(events) else None
                if next_event and next_event[1] == "DATA":
                    self.data_labels[label] = data_cursor
                else:
                    self.code_labels[label] = code_count
            elif op == "DATA":
                data_cursor += len(args)
            else:
                code_count += 1

       
        data_cursor = 0
        for line_no, op, args, original in events:
            if op == "LABEL":
                continue
            if op == "DATA":
                for value in args:
                    self.data[data_cursor] = value & 0xFF
                    data_cursor += 1
            else:
                self.instructions.append(Instruction(op, args, line_no, original.rstrip()))

        if len(self.instructions) > 256:
            raise AssemblerError("Слишком много инструкций (максимум 256)")
        self._validate_labels()
        return self.instructions, self.data, self.code_labels, self.data_labels

    @staticmethod
    def _db_values(arg: str, line_no: int) -> list[int]:
        arg = arg.strip()
        if len(arg) >= 2 and arg[0] == '"' and arg[-1] == '"':
            
            content = bytes(arg[1:-1], "utf-8").decode("unicode_escape")
            return list(content.encode("latin-1", errors="replace"))
        try:
            return [number(arg) & 0xFF]
        except ValueError as exc:
            raise AssemblerError(f"Строка {line_no}: некорректное значение DB: {arg}") from exc

    def _validate_labels(self):
        for ins in self.instructions:
            if ins.op in {"JMP", "JZ", "JNZ", "JC", "JNC", "CALL"}:
                if len(ins.args) != 1:
                    raise AssemblerError(f"Строка {ins.line}: {ins.op} ожидает одну метку/цель")
                target = ins.args[0]
                if target not in self.code_labels:
                    try:
                        number(target)
                    except ValueError:
                        raise AssemblerError(f"Строка {ins.line}: неизвестная метка {target}")


class CPU:
    def __init__(self):
        self.reset()

    def reset(self):
        self.r = {name: 0 for name in REG_NAMES}
        self.ip = 0
        self.sp = STACK_START
        self.z = 0
        self.c = 0
        self.f = 0
        self.ram = bytearray(MEM_SIZE)
        self.code: list[Instruction] = []
        self.code_labels = {}
        self.data_labels = {}
        self.running = False
        self.halted = False
        self.steps = 0
        self.output = []

    def load(self, source: str):
        assembler = Assembler()
        code, data, code_labels, data_labels = assembler.assemble(source)
        self.reset()
        self.code = code
        self.ram[:] = data
        self.code_labels = code_labels
        self.data_labels = data_labels
        return len(code)

    def _resolve(self, token: str) -> int:
        token = token.strip()
        if token in self.data_labels:
            return self.data_labels[token]
        if token in self.code_labels:
            return self.code_labels[token]
        try:
            return number(token)
        except ValueError:
            raise CPUError(f"Неизвестный операнд: {token}")

    def _read_operand(self, operand: str) -> int:
        operand = operand.strip()
        if operand in self.r:
            return self.r[operand]
        if operand.startswith("[") and operand.endswith("]"):
            inner = operand[1:-1].strip()
            address = self.r[inner] if inner in self.r else self._resolve(inner)
            return self.ram[address & 0xFF]
        return self._resolve(operand) & 0xFF

    def _write_operand(self, operand: str, value: int):
        value &= 0xFF
        operand = operand.strip()
        if operand in self.r:
            self.r[operand] = value
        elif operand.startswith("[") and operand.endswith("]"):
            inner = operand[1:-1].strip()
            address = self.r[inner] if inner in self.r else self._resolve(inner)
            self.write_memory(address, value)
        else:
            raise CPUError(f"Нельзя записать значение в операнд {operand}")

    def write_memory(self, address: int, value: int):
        address &= 0xFF
        self.ram[address] = value & 0xFF
        if DISPLAY_START <= address <= DISPLAY_END:
            char = chr(value & 0xFF) if 32 <= (value & 0xFF) <= 126 else " "
            self.output = [self.ram[i] for i in range(DISPLAY_START, DISPLAY_END + 1)]

    def _set_sub_flags(self, left: int, right: int):
        result = (left - right) & 0x1FF
        self.z = int((result & 0xFF) == 0)
        self.c = int(left < right)

    def _push(self, value: int):
        if self.sp < 0:
            raise CPUError("Переполнение стека")
        self.ram[self.sp] = value & 0xFF
        self.sp -= 1

    def _pop(self) -> int:
        if self.sp >= STACK_START:
            raise CPUError("Стек пуст")
        self.sp += 1
        return self.ram[self.sp]

    def _target(self, token: str) -> int:
        target = self._resolve(token)
        if not 0 <= target < len(self.code):
            raise CPUError(f"Переход за пределы программы: {target}")
        return target

    def step(self):
        if self.halted:
            return False
        if not 0 <= self.ip < len(self.code):
            self.halted = True
            self.running = False
            return False

        ins = self.code[self.ip]
        self.ip += 1
        op, a = ins.op, ins.args

        try:
            if op in {"HLT", "HALT"}:
                self.halted = True
                self.running = False
            elif op == "NOP":
                pass
            elif op == "MOV":
                if len(a) != 2: raise CPUError("MOV ожидает 2 операнда")
                self._write_operand(a[0], self._read_operand(a[1]))
            elif op == "ADD":
                if len(a) != 2: raise CPUError("ADD ожидает 2 операнда")
                left, right = self._read_operand(a[0]), self._read_operand(a[1])
                total = left + right
                self._write_operand(a[0], total)
                self.c = int(total > 255)
                self.z = int((total & 255) == 0)
            elif op == "SUB":
                if len(a) != 2: raise CPUError("SUB ожидает 2 операнда")
                left, right = self._read_operand(a[0]), self._read_operand(a[1])
                self._write_operand(a[0], left - right)
                self._set_sub_flags(left, right)
            elif op == "INC":
                if len(a) != 1: raise CPUError("INC ожидает 1 операнд")
                value = (self._read_operand(a[0]) + 1) & 255
                self._write_operand(a[0], value)
                self.z = int(value == 0)
            elif op == "DEC":
                if len(a) != 1: raise CPUError("DEC ожидает 1 операнд")
                value = (self._read_operand(a[0]) - 1) & 255
                self._write_operand(a[0], value)
                self.z = int(value == 0)
            elif op in {"CMP", "CP"}:
                if len(a) != 2: raise CPUError("CMP ожидает 2 операнда")
                self._set_sub_flags(self._read_operand(a[0]), self._read_operand(a[1]))
            elif op == "JMP":
                self.ip = self._target(a[0])
            elif op == "JZ":
                if self.z: self.ip = self._target(a[0])
            elif op == "JNZ":
                if not self.z: self.ip = self._target(a[0])
            elif op == "JC":
                if self.c: self.ip = self._target(a[0])
            elif op == "JNC":
                if not self.c: self.ip = self._target(a[0])
            elif op == "PUSH":
                if len(a) != 1: raise CPUError("PUSH ожидает 1 операнд")
                self._push(self._read_operand(a[0]))
            elif op == "POP":
                if len(a) != 1: raise CPUError("POP ожидает 1 операнд")
                self._write_operand(a[0], self._pop())
            elif op == "CALL":
                self._push(self.ip)
                self.ip = self._target(a[0])
            elif op == "RET":
                self.ip = self._pop()
                if not 0 <= self.ip < len(self.code):
                    raise CPUError(f"Некорректный адрес возврата: {self.ip}")
            else:
                raise CPUError(f"Неизвестная инструкция: {op}")
        except (IndexError, KeyError, ValueError) as exc:
            raise CPUError(f"Строка {ins.line}: {ins.source}: {exc}") from exc

        self.steps += 1
        return True

    def run(self, max_steps=10000, trace=False):
        self.running = True
        count = 0
        while self.running and not self.halted and count < max_steps:
            if trace:
                self.show_state()
            self.step()
            count += 1
        if count >= max_steps and not self.halted:
            self.running = False
            print(f"Достигнут лимит шагов: {max_steps}")
        return count

    def display_text(self):
        raw = self.ram[DISPLAY_START:DISPLAY_END + 1]
        return "".join(chr(b) if 32 <= b <= 126 else " " for b in raw).rstrip()

    def show_state(self):
        print(f"IP={self.ip:02X}  SP={self.sp:02X}  "
              f"A={self.r['A']:02X} B={self.r['B']:02X} "
              f"C={self.r['C']:02X} D={self.r['D']:02X}  "
              f"Z={self.z} C={self.c} F={self.f}")

    def show_memory(self, start=0, end=0xFF):
        for base in range(start, end + 1, 16):
            chunk = self.ram[base:min(base + 16, end + 1)]
            print(f"{base:02X}: " + " ".join(f"{b:02X}" for b in chunk))

    def show_display(self):
        print("+" + "-" * 26 + "+")
        print("|" + self.display_text().ljust(24)[:24] + "|")
        print("+" + "-" * 26 + "+")


def interactive(cpu: CPU):
    print("\nКоманды: help, step, run, regs, mem [начало] [конец], display, reset, quit")
    while True:
        try:
            parts = input("cpu> ").strip().split()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not parts:
            continue
        cmd = parts[0].lower()
        try:
            if cmd in {"quit", "exit", "q"}:
                return
            elif cmd == "help":
                print("step             выполнить одну инструкцию")
                print("run              выполнить до HLT")
                print("regs             показать регистры и флаги")
                print("mem [start] [end] показать память в hex")
                print("display          показать 24-символьный дисплей")
                print("reset            перезагрузить программу")
                print("quit             выход")
            elif cmd == "step":
                cpu.step()
                cpu.show_state()
                cpu.show_display()
            elif cmd == "run":
                n = cpu.run()
                print(f"Выполнено инструкций: {n}")
                cpu.show_display()
            elif cmd == "regs":
                cpu.show_state()
            elif cmd == "mem":
                start = int(parts[1], 0) if len(parts) > 1 else 0
                end = int(parts[2], 0) if len(parts) > 2 else 255
                cpu.show_memory(start, end)
            elif cmd == "display":
                cpu.show_display()
            elif cmd == "reset":
                source = getattr(cpu, "_source", None)
                if source is None:
                    print("Исходник не сохранён.")
                else:
                    cpu.load(source)
                    print("Процессор сброшен.")
            else:
                print("Неизвестная команда. Введите help.")
        except (CPUError, ValueError) as exc:
            print("Ошибка:", exc)


def main():
    parser = argparse.ArgumentParser(description="Учебный 8-битный CPU simulator")
    parser.add_argument("file", nargs="?", help="файл ассемблерной программы")
    parser.add_argument("--trace", action="store_true", help="показывать состояние на каждом шаге")
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--interactive", "-i", action="store_true", help="открыть консоль управления")
    args = parser.parse_args()

    if not args.file:
        parser.print_help()
        return 0
    try:
        source = open(args.file, encoding="utf-8").read()
        cpu = CPU()
        count = cpu.load(source)
        cpu._source = source
        print(f"Загружено инструкций: {count}")
        if args.interactive:
            interactive(cpu)
        else:
            done = cpu.run(args.max_steps, args.trace)
            print(f"\nВыполнено шагов: {done}")
            cpu.show_state()
            cpu.show_display()
            print("Первые 32 байта RAM:")
            cpu.show_memory(0, 31)
        return 0
    except (OSError, AssemblerError, CPUError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
