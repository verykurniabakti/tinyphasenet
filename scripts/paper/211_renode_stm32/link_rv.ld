ENTRY(_start)
MEMORY { FLASH (rx) : ORIGIN = 0x20000000, LENGTH = 128K
         RAM (rwx)  : ORIGIN = 0x80000000, LENGTH = 16K }
SECTIONS {
  .text : { KEEP(*(.vectors)) *(.text*) *(.rodata*) *(.srodata*) } > FLASH
  .data : { *(.data*) *(.sdata*) } > RAM
  .bss  : { *(.bss*) *(.sbss*) *(COMMON) } > RAM
  _estack = ORIGIN(RAM) + LENGTH(RAM);
}
