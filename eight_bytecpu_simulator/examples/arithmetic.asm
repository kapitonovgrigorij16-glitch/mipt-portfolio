
    MOV A, 10
    MOV B, 7
    ADD A, B
    PUSH A
    MOV A, 0
    POP A
    SUB A, B
    CMP A, 10
    JZ equal
    MOV D, 0
    JMP finish
equal:
    MOV D, 1
finish:
    HLT
