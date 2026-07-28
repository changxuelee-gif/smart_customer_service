/**
 * 智能客服系统 - 公共JavaScript
 * 包含AJAX全局配置、工具函数、通用UI组件
 */

$(document).ready(function() {
    // ==================== AJAX全局配置 ====================
    $.ajaxSetup({
        contentType: 'application/json; charset=utf-8',
        dataType: 'json',
        timeout: 60000,
        beforeSend: function(xhr) {
            xhr.setRequestHeader('Accept', 'application/json');
        }
    });

    // 全局AJAX错误处理
    $(document).ajaxError(function(event, xhr, settings, error) {
        let message = '请求失败，请稍后重试';
        if (xhr.status === 0) {
            message = '无法连接到服务器，请检查网络连接';
        } else if (xhr.status === 404) {
            message = '请求的接口不存在 (404)';
        } else if (xhr.status === 500) {
            message = '服务器内部错误 (500)';
        } else if (xhr.statusText === 'timeout') {
            message = '请求超时，请稍后重试';
        } else if (error === 'parsererror') {
            message = '数据解析错误';
        }
        showToast(message, 'danger');
    });
});

// ==================== 工具函数 ====================

/**
 * HTML转义，防止XSS
 */
function escapeHtml(text) {
    if (text === null || text === undefined) return '';
    const div = document.createElement('div');
    div.appendChild(document.createTextNode(String(text)));
    return div.innerHTML;
}

/**
 * 格式化时间戳
 */
function formatTime(timestamp) {
    if (!timestamp) return '';
    const date = new Date(timestamp);
    const year = date.getFullYear();
    const month = String(date.getMonth() + 1).padStart(2, '0');
    const day = String(date.getDate()).padStart(2, '0');
    const hours = String(date.getHours()).padStart(2, '0');
    const minutes = String(date.getMinutes()).padStart(2, '0');
    const seconds = String(date.getSeconds()).padStart(2, '0');
    return `${year}-${month}-${day} ${hours}:${minutes}:${seconds}`;
}

/**
 * 格式化相对时间
 */
function formatRelativeTime(timestamp) {
    if (!timestamp) return '';
    const now = Date.now();
    const diff = now - timestamp;
    const seconds = Math.floor(diff / 1000);
    const minutes = Math.floor(seconds / 60);
    const hours = Math.floor(minutes / 60);
    const days = Math.floor(hours / 24);

    if (seconds < 60) return '刚刚';
    if (minutes < 60) return `${minutes}分钟前`;
    if (hours < 24) return `${hours}小时前`;
    if (days < 7) return `${days}天前`;
    return formatTime(timestamp).slice(0, 10);
}

/**
 * 格式化分数为百分比
 */
function formatScore(score) {
    if (score === null || score === undefined) return '0.00%';
    return (score * 100).toFixed(2) + '%';
}

/**
 * 截断文本
 */
function truncateText(text, maxLength) {
    if (!text) return '';
    if (text.length <= maxLength) return text;
    return text.slice(0, maxLength) + '...';
}

/**
 * 生成UUID（简易版）
 */
function generateUUID() {
    return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function(c) {
        const r = Math.random() * 16 | 0;
        const v = c === 'x' ? r : (r & 0x3 | 0x8);
        return v.toString(16);
    });
}

// ==================== UI组件 ====================

/**
 * 显示Toast提示
 */
function showToast(message, type = 'success', duration = 3000) {
    const toastId = 'toast_' + Date.now();
    const iconMap = {
        'success': 'bi-check-circle-fill text-success',
        'danger': 'bi-exclamation-triangle-fill text-danger',
        'warning': 'bi-exclamation-circle-fill text-warning',
        'info': 'bi-info-circle-fill text-info'
    };
    const icon = iconMap[type] || iconMap['info'];

    const toastHtml = `
        <div id="${toastId}" class="toast align-items-center border-0" role="alert" aria-live="assertive" aria-atomic="true">
            <div class="d-flex">
                <div class="toast-body d-flex align-items-center">
                    <i class="bi ${icon} me-2 fs-5"></i>
                    <span>${escapeHtml(message)}</span>
                </div>
                <button type="button" class="btn-close me-2 m-auto" data-bs-dismiss="toast"></button>
            </div>
        </div>
    `;

    $('#toastContainer').append(toastHtml);
    const toastElement = document.getElementById(toastId);
    const toast = new bootstrap.Toast(toastElement, { delay: duration });
    toast.show();

    $(toastElement).on('hidden.bs.toast', function() {
        $(this).remove();
    });
}

/**
 * 显示加载中遮罩
 */
function showLoading(selector, text = '加载中...') {
    const $el = $(selector);
    if ($el.find('.loading-overlay').length > 0) return;

    const loadingHtml = `
        <div class="loading-overlay position-absolute top-0 start-0 w-100 h-100 d-flex align-items-center justify-content-center bg-white bg-opacity-75" style="z-index: 10;">
            <div class="text-center">
                <div class="spinner-border text-primary mb-2" role="status">
                    <span class="visually-hidden">Loading...</span>
                </div>
                <div class="text-muted small">${escapeHtml(text)}</div>
            </div>
        </div>
    `;

    $el.css('position', 'relative').append(loadingHtml);
}

/**
 * 隐藏加载中遮罩
 */
function hideLoading(selector) {
    $(selector).find('.loading-overlay').remove();
}

/**
 * 显示确认对话框
 */
function showConfirm(title, message, callback) {
    const modalId = 'confirmModal_' + Date.now();
    const modalHtml = `
        <div class="modal fade" id="${modalId}" tabindex="-1">
            <div class="modal-dialog modal-dialog-centered">
                <div class="modal-content">
                    <div class="modal-header">
                        <h5 class="modal-title"><i class="bi bi-question-circle me-2 text-warning"></i>${escapeHtml(title)}</h5>
                        <button type="button" class="btn-close" data-bs-dismiss="modal"></button>
                    </div>
                    <div class="modal-body">
                        <p class="mb-0">${escapeHtml(message)}</p>
                    </div>
                    <div class="modal-footer">
                        <button type="button" class="btn btn-secondary" data-bs-dismiss="modal">取消</button>
                        <button type="button" class="btn btn-primary" id="${modalId}_confirm">确定</button>
                    </div>
                </div>
            </div>
        </div>
    `;

    $('body').append(modalHtml);
    const modalEl = document.getElementById(modalId);
    const modal = new bootstrap.Modal(modalEl);
    modal.show();

    $(`#${modalId}_confirm`).on('click', function() {
        modal.hide();
        if (typeof callback === 'function') {
            callback();
        }
    });

    $(modalEl).on('hidden.bs.modal', function() {
        $(this).remove();
    });
}

/**
 * 格式化JSON显示（带语法高亮简易版）
 */
function formatJson(obj) {
    if (typeof obj !== 'string') {
        obj = JSON.stringify(obj, null, 2);
    }
    return obj;
}

/**
 * API请求封装
 */
function apiRequest(method, url, data, successCallback, errorCallback) {
    const options = {
        url: url,
        method: method,
        success: function(res) {
            if (res.code === 0) {
                if (typeof successCallback === 'function') {
                    successCallback(res.data, res.msg);
                }
            } else {
                showToast(res.msg || '操作失败', 'danger');
                if (typeof errorCallback === 'function') {
                    errorCallback(res);
                }
            }
        },
        error: function(xhr) {
            let msg = '请求失败';
            try {
                const res = JSON.parse(xhr.responseText);
                msg = res.msg || msg;
            } catch (e) {}
            showToast(msg, 'danger');
            if (typeof errorCallback === 'function') {
                errorCallback(xhr);
            }
        }
    };

    if (data && method.toUpperCase() !== 'GET') {
        options.data = JSON.stringify(data);
    } else if (data && method.toUpperCase() === 'GET') {
        options.url += '?' + $.param(data);
    }

    $.ajax(options);
}

// ==================== 导航栏激活状态 ====================
$(document).ready(function() {
    const currentPath = window.location.pathname;
    $('.navbar-nav .nav-link, .dropdown-item').each(function() {
        const href = $(this).attr('href');
        if (href === currentPath) {
            $(this).addClass('active');
            if ($(this).hasClass('dropdown-item')) {
                $(this).closest('.dropdown').find('.nav-link').addClass('active');
            }
        }
    });
});
