// 设置页: 外观主题(深色/浅色) + 推理后端 + 字幕语言
// 变更即时写入 Preferences 并应用到当前窗口; 跨页面经 AppStorage 联动
import { router } from '@kit.ArkUI';
import { ConfigurationConstant } from '@kit.AbilityKit';
import {
  SettingsStore,
  KEY_THEME,
  KEY_BACKEND,
  THEME_DARK,
  THEME_LIGHT,
  BACKEND_CPU,
  BACKEND_NPU
} from '../common/Settings';

@Entry
@Component
struct SettingsPage {
  @StorageLink('ss_theme') theme: string = THEME_DARK;
  @StorageLink('ss_backend') backend: string = BACKEND_CPU;
  @StorageLink('ss_running') running: boolean = false;

  private getBackendLabel(): string {
    return this.backend === BACKEND_CPU ? 'CPU (sherpa-onnx)' : 'NPU (RK3588)';
  }

  // 应用主题(ability 级配色模式, 与系统深色模式无关)
  private applyTheme(): void {
    try {
      getContext(this).getApplicationContext().setColorMode(this.theme === THEME_LIGHT
        ? ConfigurationConstant.ColorMode.COLOR_MODE_LIGHT
        : ConfigurationConstant.ColorMode.COLOR_MODE_DARK);
    } catch (e) {
    }
  }

  private onThemeSelect(kind: string): void {
    if (kind === this.theme) {
      return;
    }
    this.theme = kind;
    SettingsStore.save(getContext(this), KEY_THEME, kind);
    this.applyTheme();
  }

  // 外观选项卡: 迷你预览 + 标签, 选中高亮描边
  @Builder
  themeCard(kind: string, label: string, previewBg: string, previewBar: string, previewBody: string) {
    Column() {
      Column() {
        Row()
          .width('100%')
          .height(8)
          .borderRadius(3)
          .backgroundColor(previewBar)
        Row()
          .width('72%')
          .height(8)
          .borderRadius(3)
          .backgroundColor(previewBody)
          .margin({ top: 6 })
        Row()
          .width('52%')
          .height(8)
          .borderRadius(3)
          .backgroundColor(previewBody)
          .margin({ top: 4 })
      }
      .width('100%')
      .height(64)
      .padding(8)
      .backgroundColor(previewBg)
      .borderRadius(8)
      .alignItems(HorizontalAlign.Start)

      Row() {
        Text(label)
          .fontSize(13)
          .fontColor($r('app.color.text_primary'))
        Blank()
        if (this.theme === kind) {
          Text('✓')
            .fontSize(14)
            .fontColor($r('app.color.accent'))
        }
      }
      .width('100%')
      .margin({ top: 8 })
    }
    .width('100%')
    .padding(10)
    .backgroundColor($r('app.color.card_bg'))
    .borderRadius(12)
    .border({
      width: 2,
      color: this.theme === kind ? $r('app.color.accent') : $r('app.color.divider_color')
    })
    .onClick(() => {
      this.onThemeSelect(kind);
    })
  }

  build() {
    Column() {
      // 标题栏
      Row() {
        // 返回图标: base 黑色 / dark 白色, 随主题自动切换
        Image($r('app.media.ic_back'))
          .width(24)
          .height(24)
          .objectFit(ImageFit.Contain)
          .onClick(() => {
            router.back();
          })
        Text('设置')
          .fontSize(20)
          .fontWeight(FontWeight.Bold)
          .fontColor($r('app.color.text_primary'))
          .margin({ left: 12 })
      }
      .width('100%')
      .height(56)
      .padding({ left: 16, right: 16 })
      .alignItems(VerticalAlign.Center)

      Scroll() {
        Column() {
          // 外观
          Text('外观')
            .fontSize(15)
            .fontWeight(FontWeight.Bold)
            .fontColor($r('app.color.text_primary'))
            .margin({ bottom: 12 })
            .alignSelf(ItemAlign.Start)

          Row() {
            Column() {
              this.themeCard(THEME_DARK, '深色', '#12121E', '#26263A', '#3A3A55')
            }
            .layoutWeight(1)
            Column() {
              this.themeCard(THEME_LIGHT, '浅色', '#F3F4F8', '#FFFFFF', '#D8DBE6')
            }
            .layoutWeight(1)
            .margin({ left: 12 })
          }
          .width('100%')
          .padding({ left: 16, right: 16, top: 8, bottom: 8 })

          Divider()
            .color($r('app.color.divider_color'))
            .width('88%')
            .margin({ top: 8, bottom: 8 })

          // 识别
          Text('识别')
            .fontSize(15)
            .fontWeight(FontWeight.Bold)
            .fontColor($r('app.color.text_primary'))
            .margin({ bottom: 12 })
            .alignSelf(ItemAlign.Start)

          Column() {
            Row() {
              Text('推理后端')
                .fontSize(14)
                .fontColor($r('app.color.text_secondary'))
              Blank()
              Text(this.getBackendLabel())
                .fontSize(14)
                .fontColor($r('app.color.text_primary'))
                .textAlign(TextAlign.Center)
                .backgroundColor($r('app.color.chip_bg'))
                .borderRadius(8)
                .height(40)
                .width('55%')
                .bindMenu([
                  {
                    value: 'CPU (sherpa-onnx)',
                    action: () => {
                      if (!this.running) {
                        this.backend = BACKEND_CPU;
                        SettingsStore.save(getContext(this), KEY_BACKEND, BACKEND_CPU);
                      }
                    }
                  },
                  {
                    value: 'NPU (RK3588)',
                    action: () => {
                      if (!this.running) {
                        this.backend = BACKEND_NPU;
                        SettingsStore.save(getContext(this), KEY_BACKEND, BACKEND_NPU);
                      }
                    }
                  }
                ])
            }
            .width('100%')
            .height(48)
            .alignItems(VerticalAlign.Center)

            Row() {
              Text('字幕语言')
                .fontSize(14)
                .fontColor($r('app.color.text_secondary'))
              Blank()
              // Paraformer 中英双语模型同时识别中文与 English, 无需切换
              Text('中文 + English')
                .fontSize(14)
                .fontColor($r('app.color.text_primary'))
                .textAlign(TextAlign.Center)
                .height(40)
                .width('55%')
            }
            .width('100%')
            .height(48)
            .alignItems(VerticalAlign.Center)

            if (this.running) {
              Text('识别进行中, 停止后可切换推理后端')
                .fontSize(11)
                .fontColor($r('app.color.error_color'))
                .margin({ top: 8 })
                .alignSelf(ItemAlign.Start)
            }
          }
          .width('100%')
          .padding({ left: 16, right: 16, top: 12, bottom: 12 })
          .backgroundColor($r('app.color.card_bg'))
          .borderRadius(16)
          .margin({ bottom: 32 })
        }
        .width('100%')
        .alignItems(HorizontalAlign.Start)
      }
      .layoutWeight(1)
      .width('100%')
      .align(Alignment.Top)
      .scrollBar(BarState.Off)
    }
    .width('100%')
    .height('100%')
    .padding({ left: 16, right: 16 })
    .backgroundColor($r('app.color.page_bg'))
  }
}
