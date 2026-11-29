#include <stdint.h>

struct GPIO_TypeDef {
    volatile uint32_t MODER, OTYPER, OSPEEDR, PUPDR, IDR, ODR, BSRR, LCKR, AFR[2];
};

struct RCC_TypeDef {
    volatile uint32_t CR, PLLCFGR, CFGR, CIR, AHB1RSTR, AHB2RSTR, AHB3RSTR, RESERVED0;
    volatile uint32_t APB1RSTR, APB2RSTR, RESERVED1[2], AHB1ENR, AHB2ENR, AHB3ENR, RESERVED2;
    volatile uint32_t APB1ENR, APB2ENR;
};

struct DAC_TypeDef {
    volatile uint32_t CR, SWTRIGR, DHR12R1, DHR12L1, DHR8R1, DHR12R2, DHR12L2, DHR8R2, DHR12RD, DHR12LD, DHR8RD, DOR1, DOR2, SR;
};

struct TIM_TypeDef {
    volatile uint32_t CR1, CR2, SMCR, DIER, SR, EGR, CCMR1, CCMR2, CCER, CNT, PSC, ARR, RCR, CCR1, CCR2, CCR3, CCR4, BDTR, DCR, DMAR;
};

#define RCC     ((RCC_TypeDef *)  0x40023800UL)
#define GPIOA   ((GPIO_TypeDef *) 0x40020000UL)
#define GPIOB   ((GPIO_TypeDef *) 0x40020400UL)
#define GPIOC   ((GPIO_TypeDef *) 0x40020800UL)
#define GPIOD   ((GPIO_TypeDef *) 0x40020C00UL)
#define GPIOE   ((GPIO_TypeDef *) 0x40021000UL)
#define DAC     ((DAC_TypeDef *)  0x40007400UL)
#define TIM2    ((TIM_TypeDef *)  0x40000000UL)
#define TIM3    ((TIM_TypeDef *)  0x40000400UL)
#define TIM4    ((TIM_TypeDef *)  0x40000800UL)
#define TIM1    ((TIM_TypeDef *)  0x40010000UL)
#define NVIC_ISER0 (*(volatile uint32_t *)0xE000E100UL)

constexpr uint16_t DAC_ZERO          = 0U;
constexpr uint16_t DAC_DEADBAND_JUMP = 23200U;
constexpr uint16_t DAC_MIN_RUN       = 24000U;
constexpr uint16_t DAC_MAX_CLAMP     = 56000U;
constexpr uint16_t DAC_SLEW_STEP     = 320U;
constexpr uint32_t WDG_TIMEOUT_TICKS = 300U;
constexpr uint32_t HALL_ZERO_TICKS   = 50U;

constexpr int32_t  STEER_STEPS_PER_REV  = 3200;
constexpr int32_t  STEER_LIMIT_STEPS    = 6400;
constexpr uint32_t STEER_IDLE_OFF_TICKS = 30000U;

constexpr int32_t  BRAKE_PRELOAD_STEPS  = 4000;
constexpr int32_t  BRAKE_MAX_STEPS      = 4800;

constexpr uint8_t DIR_FORWARD = 0U;
constexpr uint8_t DIR_REVERSE = 1U;

struct SharedHostMailbox {
    volatile uint8_t  cmd;
    volatile uint8_t  rpm_step;
    volatile uint16_t current_dac;
    volatile uint32_t heartbeat;
    volatile uint32_t hall_period_us;
    volatile uint8_t  signals;
    volatile uint8_t  estop_active;
    volatile int16_t  steer_cmd_steps;
    volatile int32_t  steer_cur_steps;
    volatile int32_t  brake_cur_steps;
    volatile int32_t  encoder_count;
};

#define HOST_BOX ((SharedHostMailbox *)0x20010000UL)

struct InternalState {
    volatile uint8_t  target_dir;
    volatile uint8_t  actual_dir;
    volatile uint16_t target_dac;
    volatile uint16_t current_dac;
    volatile uint32_t last_hb;
    volatile uint32_t wdg_counter;
    volatile uint32_t hall_idle_ticks;
    volatile uint32_t blink_ticks;
    volatile int32_t  brake_target_steps;
    volatile int32_t  brake_current_steps;
    volatile int32_t  steer_target_steps;
    volatile int32_t  steer_current_steps;
} state = {DIR_FORWARD, DIR_FORWARD, 0, 0, 0, 0, 0, 0, BRAKE_PRELOAD_STEPS, 0, 0, 0};

static inline void Apply_Direction_Pin(uint8_t dir) {
    if (dir == DIR_FORWARD) {
        GPIOA->BSRR = (1U << (6 + 16));
    } else {
        GPIOA->BSRR = (1U << 6);
    }
    state.actual_dir = dir;
}

static inline void Write_DAC_Safe(uint16_t val_16bit) {
    if (val_16bit > DAC_MAX_CLAMP) {
        val_16bit = DAC_MAX_CLAMP;
    }
    DAC->DHR12L1 = val_16bit;
    HOST_BOX->current_dac = val_16bit;
}

void Mailbox_Init(void) {
    HOST_BOX->cmd             = 'N';
    HOST_BOX->rpm_step        = 28;
    HOST_BOX->current_dac     = 0;
    HOST_BOX->heartbeat       = 0;
    HOST_BOX->hall_period_us  = 0;
    HOST_BOX->signals         = 0;
    HOST_BOX->estop_active    = 0;
    HOST_BOX->steer_cmd_steps = 0;
    HOST_BOX->steer_cur_steps = 0;
    HOST_BOX->brake_cur_steps = 0;
    HOST_BOX->encoder_count   = 0;
}

void GPIO_Init(void) {
    RCC->AHB1ENR |= (1U << 0) | (1U << 1) | (1U << 2) | (1U << 3) | (1U << 4);

    GPIOA->MODER |=  (3U << (4 * 2));
    GPIOA->MODER &= ~(3U << (6 * 2));
    GPIOA->MODER |=  (1U << (6 * 2));
    GPIOA->BSRR   =  (1U << (6 + 16));

    GPIOE->MODER &= ~(3U << (11 * 2));
    GPIOE->MODER |=  (2U << (11 * 2));
    GPIOE->PUPDR &= ~(3U << (11 * 2));
    GPIOE->PUPDR |=  (2U << (11 * 2));
    GPIOE->AFR[1] &= ~(0xFU << ((11 - 8) * 4));
    GPIOE->AFR[1] |=  (1U   << ((11 - 8) * 4));

    GPIOE->MODER &= ~(3U << (7 * 2));
    GPIOE->MODER |=  (1U << (7 * 2));
    GPIOE->BSRR   =  (1U << 7);

    GPIOD->MODER &= ~(3U << (4 * 2));
    GPIOD->MODER |=  (1U << (4 * 2));
    GPIOD->BSRR   =  (1U << (4 + 16));

    GPIOC->MODER &= ~((3U << (0 * 2)) | (3U << (1 * 2)) | (3U << (2 * 2)) | (3U << (13 * 2)));
    GPIOC->MODER |=  ((1U << (0 * 2)) | (1U << (1 * 2)) | (1U << (2 * 2)) | (1U << (13 * 2)));
    GPIOC->BSRR   =  (1U << (0 + 16)) | (1U << (1 + 16)) | (1U << (2 + 16)) | (1U << (13 + 16));

    GPIOE->MODER &= ~((3U << (2 * 2)) | (3U << (3 * 2)) | (3U << (4 * 2)) | (3U << (5 * 2)) | (3U << (6 * 2)));
    GPIOE->MODER |=  ((1U << (2 * 2)) | (1U << (3 * 2)) | (1U << (4 * 2)) | (1U << (5 * 2)) | (1U << (6 * 2)));
    GPIOE->OSPEEDR |= (3U << (2 * 2)) | (3U << (3 * 2)) | (3U << (4 * 2)) | (3U << (5 * 2)) | (3U << (6 * 2));
    GPIOE->BSRR   =  (1U << (2 + 16)) | (1U << (3 + 16)) | (1U << (4 + 16)) | (1U << (5 + 16)) | (1U << (6 + 16));

    GPIOB->MODER &= ~((3U << (4 * 2)) | (3U << (5 * 2)));
    GPIOB->MODER |=  ((2U << (4 * 2)) | (2U << (5 * 2)));
    GPIOB->PUPDR &= ~((3U << (4 * 2)) | (3U << (5 * 2)));
    GPIOB->PUPDR |=  ((1U << (4 * 2)) | (1U << (5 * 2)));
    GPIOB->AFR[0] &= ~((0xFU << (4 * 4)) | (0xFU << (5 * 4)));
    GPIOB->AFR[0] |=  ((2U   << (4 * 4)) | (2U   << (5 * 4)));
}

void DAC1_Init(void) {
    RCC->APB1ENR |= (1U << 29);
    DAC->DHR12L1 = 0;
    DAC->CR &= ~(1U << 1);
    DAC->CR |=  (1U << 0);
}

void TIM1_PE11_InputCapture_Init(uint32_t apb2_tim_clk) {
    RCC->APB2ENR |= (1U << 0);
    TIM1->PSC = (apb2_tim_clk / 100000U) - 1U;
    TIM1->ARR = 0xFFFF;
    TIM1->CCMR1 |= (1U << 8) | (3U << 12);
    TIM1->CCER  |= (1U << 4);
    TIM1->DIER  |= (1U << 2);
    TIM1->CR1   |= (1U << 0);
    NVIC_ISER0  |= (1U << 27);
}

void TIM3_Encoder_Init(void) {
    RCC->APB1ENR |= (1U << 1);
    TIM3->ARR   = 0xFFFF;
    TIM3->SMCR  = 3U;
    TIM3->CCMR1 = (1U << 0) | (1U << 8) | (3U << 4) | (3U << 12);
    TIM3->CCER  = 0U;
    TIM3->CNT   = 0U;
    TIM3->CR1  |= (1U << 0);
}

void TIM4_50us_FastStepperLoop_Init(uint32_t apb1_tim_clk) {
    RCC->APB1ENR |= (1U << 2);
    TIM4->PSC   = (apb1_tim_clk / 1000000U) - 1U;
    TIM4->ARR   = 50U - 1U;
    TIM4->DIER |= (1U << 0);
    TIM4->CR1  |= (1U << 0);
    NVIC_ISER0 |= (1U << 30);
}

void TIM2_10ms_ControlLoop_Init(uint32_t apb1_tim_clk) {
    RCC->APB1ENR |= (1U << 0);
    TIM2->PSC = (apb1_tim_clk / 1000000U) - 1U;
    TIM2->ARR = 10000U - 1U;
    TIM2->DIER |= (1U << 0);
    TIM2->CR1  |= (1U << 0);
    NVIC_ISER0 |= (1U << 28);
}

static inline void Update_Lights(bool brake_on) {
    if (brake_on) {
        GPIOC->BSRR = (1U << 2);
    } else {
        GPIOC->BSRR = (1U << (2 + 16));
    }

    state.blink_ticks++;
    bool flash = ((state.blink_ticks / 40U) % 2U) == 0U;
    uint8_t sig = HOST_BOX->signals;

    if ((sig & 0x01U) && flash) {
        GPIOC->BSRR = (1U << 0);
    } else {
        GPIOC->BSRR = (1U << (0 + 16));
    }

    if ((sig & 0x02U) && flash) {
        GPIOC->BSRR = (1U << 1);
    } else {
        GPIOC->BSRR = (1U << (1 + 16));
    }
}

extern "C" void TIM4_IRQHandler(void) {
    static uint8_t  pul1_state       = 0;
    static uint8_t  pul2_state       = 0;
    static uint16_t brake_div_cnt    = 0;
    static uint16_t steer_div_cnt    = 0;
    static uint16_t steer_ramp_div   = 3U;
    static uint32_t steer_idle_ticks = 0;

    if (TIM4->SR & (1U << 0)) {
        TIM4->SR &= ~(1U << 0);

        if (state.brake_current_steps < state.brake_target_steps) {
            GPIOC->BSRR = (1U << 13);

            uint16_t step_divider = 20U;
            if (state.brake_current_steps >= BRAKE_PRELOAD_STEPS) {
                int32_t ramp_pos = state.brake_current_steps - BRAKE_PRELOAD_STEPS;
                step_divider = 80U + static_cast<uint16_t>(
                    (ramp_pos * 240) / (BRAKE_MAX_STEPS - BRAKE_PRELOAD_STEPS)
                );
            }

            brake_div_cnt++;
            if (brake_div_cnt >= step_divider) {
                brake_div_cnt = 0;
                pul1_state ^= 1U;
                if (pul1_state) {
                    GPIOE->BSRR = (1U << 5);
                } else {
                    GPIOE->BSRR = (1U << (5 + 16));
                    state.brake_current_steps++;
                }
            }
        } else if (state.brake_current_steps > state.brake_target_steps) {
            GPIOC->BSRR = (1U << (13 + 16));
            brake_div_cnt++;
            if (brake_div_cnt >= 20U) {
                brake_div_cnt = 0;
                pul1_state ^= 1U;
                if (pul1_state) {
                    GPIOE->BSRR = (1U << 5);
                } else {
                    GPIOE->BSRR = (1U << (5 + 16));
                    state.brake_current_steps--;
                }
            }
        } else {
            GPIOE->BSRR = (1U << (5 + 16));
            pul1_state = 0;
            brake_div_cnt = 0;
        }

        int32_t steer_diff = state.steer_target_steps - state.steer_current_steps;

        if (steer_diff != 0) {
            GPIOE->BSRR = (1U << (2 + 16));
            steer_idle_ticks = 0;

            if (steer_diff > 0) {
                GPIOE->BSRR = (1U << 4);
            } else {
                GPIOE->BSRR = (1U << (4 + 16));
                steer_diff = -steer_diff;
            }

            uint16_t target_div = (steer_diff < 120) ? 2U : 1U;
            if (steer_ramp_div > target_div) {
                static uint8_t ramp_tick = 0;
                if (++ramp_tick >= 30U) {
                    ramp_tick = 0;
                    steer_ramp_div--;
                }
            } else {
                steer_ramp_div = target_div;
            }

            steer_div_cnt++;
            if (steer_div_cnt >= steer_ramp_div) {
                steer_div_cnt = 0;
                pul2_state ^= 1U;
                if (pul2_state) {
                    GPIOE->BSRR = (1U << 6);
                } else {
                    GPIOE->BSRR = (1U << (6 + 16));
                    if (state.steer_target_steps > state.steer_current_steps) {
                        state.steer_current_steps++;
                    } else {
                        state.steer_current_steps--;
                    }
                }
            }
        } else {
            GPIOE->BSRR    = (1U << (6 + 16));
            pul2_state     = 0;
            steer_div_cnt  = 0;
            steer_ramp_div = 3U;

            if (steer_idle_ticks < STEER_IDLE_OFF_TICKS) {
                steer_idle_ticks++;
            } else {
                GPIOE->BSRR = (1U << 2);
            }
        }

        HOST_BOX->brake_cur_steps = state.brake_current_steps;
        HOST_BOX->steer_cur_steps = state.steer_current_steps;
    }
}

extern "C" void TIM2_IRQHandler(void) {
    if (TIM2->SR & (1U << 0)) {
        TIM2->SR &= ~(1U << 0);

        static uint16_t prev_enc_cnt = 0;
        uint16_t curr_enc_cnt = static_cast<uint16_t>(TIM3->CNT);
        HOST_BOX->encoder_count += static_cast<int16_t>(curr_enc_cnt - prev_enc_cnt);
        prev_enc_cnt = curr_enc_cnt;

        state.hall_idle_ticks++;
        if (state.hall_idle_ticks > HALL_ZERO_TICKS) {
            HOST_BOX->hall_period_us = 0;
        }

        int32_t req_steer = static_cast<int32_t>(HOST_BOX->steer_cmd_steps);
        if (req_steer > STEER_LIMIT_STEPS)  req_steer = STEER_LIMIT_STEPS;
        if (req_steer < -STEER_LIMIT_STEPS) req_steer = -STEER_LIMIT_STEPS;
        state.steer_target_steps = req_steer;

        bool hw_estop = false;
        HOST_BOX->estop_active = 0U;

        uint32_t current_hb = HOST_BOX->heartbeat;
        if (current_hb != state.last_hb) {
            state.last_hb     = current_hb;
            state.wdg_counter = 0;
        } else {
            state.wdg_counter++;
        }

        uint8_t step_idx = HOST_BOX->rpm_step;
        if (step_idx < 1U)  step_idx = 1U;
        if (step_idx > 50U) step_idx = 50U;

        uint16_t computed_dac = DAC_MIN_RUN + static_cast<uint16_t>(
            (static_cast<uint32_t>(step_idx - 1U) * (DAC_MAX_CLAMP - DAC_MIN_RUN)) / 49U
        );

        char cmd = static_cast<char>(HOST_BOX->cmd);
        bool brake_cmd = (cmd == 'B' || cmd == 'b');

        if (hw_estop || state.wdg_counter > WDG_TIMEOUT_TICKS || brake_cmd) {
            state.target_dac  = DAC_ZERO;
            state.current_dac = DAC_ZERO;
            Write_DAC_Safe(DAC_ZERO);
            state.brake_target_steps = (hw_estop || brake_cmd) ? BRAKE_MAX_STEPS : BRAKE_PRELOAD_STEPS;
            Update_Lights(hw_estop || brake_cmd);
            return;
        }

        state.brake_target_steps = BRAKE_PRELOAD_STEPS;

        if (cmd == 'W' || cmd == 'w') {
            state.target_dir = DIR_FORWARD;
            state.target_dac = computed_dac;
        } else if (cmd == 'S' || cmd == 's') {
            state.target_dir = DIR_REVERSE;
            state.target_dac = computed_dac;
        } else {
            state.target_dac = DAC_ZERO;
        }

        if (state.target_dir != state.actual_dir) {
            if (state.current_dac > DAC_DEADBAND_JUMP) {
                state.current_dac -= 450;
                if (state.current_dac < DAC_DEADBAND_JUMP) {
                    state.current_dac = DAC_ZERO;
                }
            } else {
                state.current_dac = DAC_ZERO;
                Apply_Direction_Pin(state.target_dir);
            }
            Write_DAC_Safe(state.current_dac);
            Update_Lights(true);
            return;
        }

        bool is_decelerating = false;
        if (state.target_dac > state.current_dac) {
            if (state.current_dac < DAC_DEADBAND_JUMP) {
                state.current_dac = DAC_DEADBAND_JUMP;
            } else {
                uint16_t diff = state.target_dac - state.current_dac;
                state.current_dac += (diff > DAC_SLEW_STEP) ? DAC_SLEW_STEP : diff;
            }
        } else if (state.target_dac < state.current_dac) {
            is_decelerating = true;
            if (state.current_dac > (DAC_DEADBAND_JUMP + 450)) {
                state.current_dac -= 450;
            } else {
                state.current_dac = DAC_ZERO;
            }
        }

        Write_DAC_Safe(state.current_dac);
        Update_Lights(is_decelerating && state.current_dac > 0);
    }
}

extern "C" void TIM1_CC_IRQHandler(void) {
    static uint16_t prev_capture = 0;
    if (TIM1->SR & (1U << 2)) {
        uint16_t curr_capture = static_cast<uint16_t>(TIM1->CCR2);
        uint16_t diff_ticks   = static_cast<uint16_t>(curr_capture - prev_capture);
        HOST_BOX->hall_period_us = static_cast<uint32_t>(diff_ticks) * 10UL;
        prev_capture = curr_capture;
        state.hall_idle_ticks = 0;
    }
}

extern "C" void SystemInit(void) {
    *(volatile uint32_t *)0xE000ED88UL |= (0xFU << 20);
}

int main(void) {
    Mailbox_Init();
    GPIO_Init();
    DAC1_Init();
    TIM3_Encoder_Init();

    TIM2_10ms_ControlLoop_Init(16000000U);
    TIM4_50us_FastStepperLoop_Init(16000000U);
    TIM1_PE11_InputCapture_Init(16000000U);

    while (1) {
        __asm volatile ("nop");
    }
}
