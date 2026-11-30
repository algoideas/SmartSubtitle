// 设置持久化层: 主题 / 推理后端 / 字幕语言
// 数据存于 Preferences(应用沙箱 preferences 文件); 页面间经 AppStorage 联动:
// ss_theme / ss_backend / ss_language / ss_running
import preferences from '@ohos.data.preferences';
import { Context } from '@kit.AbilityKit';

export const PREF_NAME = 'ss_settings';
export const KEY_THEME = 'theme';
export const KEY_BACKEND = 'backend';
export const KEY_LANGUAGE = 'language';

export const THEME_DARK = 'dark';
export const THEME_LIGHT = 'light';
export const BACKEND_CPU = 'cpu';
export const BACKEND_NPU = 'npu';

export class SettingsStore {
  // 注册 AppStorage 默认值(必须在任何页面构建前执行, 保证 @StorageLink 键存在)
  static initDefaults(): void {
    AppStorage.setOrCreate('ss_theme', THEME_DARK);
    AppStorage.setOrCreate('ss_backend', BACKEND_CPU);
    AppStorage.setOrCreate('ss_language', 'zh');
    AppStorage.setOrCreate('ss_running', false);
  }

  // 读取持久化设置进 AppStorage(失败时保持默认值)
  static async load(context: Context): Promise<void> {
    SettingsStore.initDefaults();
    try {
      const prefs = await preferences.getPreferences(context, PREF_NAME);
      AppStorage.set('ss_theme', (await prefs.get(KEY_THEME, THEME_DARK)) as string);
      AppStorage.set('ss_backend', (await prefs.get(KEY_BACKEND, BACKEND_CPU)) as string);
      AppStorage.set('ss_language', (await prefs.get(KEY_LANGUAGE, 'zh')) as string);
    } catch (e) {
      // 读取失败保持默认值
    }
  }

  // 单项设置落盘(当前会话的 AppStorage 已由调用方先行更新)
  static async save(context: Context, key: string, value: string): Promise<void> {
    try {
      const prefs = await preferences.getPreferences(context, PREF_NAME);
      await prefs.put(key, value);
      await prefs.flush();
    } catch (e) {
      // 保存失败不影响当前会话
    }
  }
}
