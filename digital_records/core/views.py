import json

from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import UserCreationForm
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from .forms import RecordForm
from .models import Record
from .rag import answer_user_question, delete_record_chunks, index_record


def user_login(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')
        user = authenticate(request, username=username, password=password)
        if user:
            login(request, user)
            return redirect('dashboard')
        return render(request, 'login.html', {'error': 'Invalid Credentials'})
    return render(request, 'login.html')


def user_signup(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            user = form.save()
            login(request, user)
            return redirect('dashboard')
    else:
        form = UserCreationForm()
    return render(request, 'signup.html', {'form': form})


@login_required
def user_logout(request):
    logout(request)
    return redirect('login')


@login_required
def dashboard(request):
    records = Record.objects.filter(user=request.user).order_by('-uploaded_at')
    return render(request, 'dashboard.html', {'records': records})


@login_required
def upload_record(request):
    if request.method == 'POST':
        form = RecordForm(request.POST, request.FILES)
        if form.is_valid():
            record = form.save(commit=False)
            record.user = request.user
            record.save()

            rag_result = index_record(record)
            success_msg = f"Record '{record.title}' uploaded! {rag_result['message']}"
            return render(request, 'upload.html', {'form': RecordForm(), 'success': success_msg})
    else:
        form = RecordForm()
    return render(request, 'upload.html', {'form': form})


@login_required
def records(request):
    user_records = Record.objects.filter(user=request.user).order_by('-uploaded_at')
    return render(request, 'records.html', {'records': user_records})


@login_required
@require_POST
def delete_record(request, record_id):
    record = get_object_or_404(Record, id=record_id, user=request.user)
    delete_record_chunks(record.id)
    if record.file:
        record.file.delete(save=False)
    record.delete()
    return redirect('records')


@login_required
@require_POST
def ai_chat(request):
    try:
        data = json.loads(request.body.decode('utf-8'))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return JsonResponse({'reply': 'Invalid JSON payload.', 'sources': []}, status=400)

    user_message = data.get('message', '')
    result = answer_user_question(user_id=request.user.id, question=user_message)
    return JsonResponse(result)
